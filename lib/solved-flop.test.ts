import { readFileSync } from 'node:fs';
import path from 'node:path';
import { createHash } from 'node:crypto';
import { afterAll, beforeAll, describe, it, expect, vi } from 'vitest';
import catalog from '@/data/solved-spots/flop-catalog.json';
import { decodeFlopShard, validateFlopManifest, type FlopNode } from '@/lib/solved-flop';
import { beginSpotAction, loadSolvedSpot, prepareSpotSession, sessionNode, spotActions, spotCombo, startSpot, SPOT_SEATS, type SpotCatalogEntry } from '@/lib/solved-spots';
import { applyAction, seededRandom } from '@/lib/practice-engine';
import { evaluate } from '@/lib/evaluator';
import type { HandState } from '@/lib/practice-types';

describe.each(catalog as SpotCatalogEntry[])('pinned complete flop library: $id',(entry)=>{
  const bytes=readFileSync(path.join(process.cwd(),'public',entry.url));
  const manifest=validateFlopManifest(JSON.parse(bytes.toString()));
  const directory=path.join(process.cwd(),'public',path.dirname(entry.url));
  const nodes=new Map<number,FlopNode>();
  // Decode one study at a time: broader corpora must not all stay resident in the
  // test worker. Every installed study still receives the complete exact checks.
  beforeAll(()=>{
    for(const shard of manifest.shards){
      const b=readFileSync(path.join(directory,`${shard.sha256}.bin`));
      if(createHash('sha256').update(b).digest('hex')!==shard.sha256) throw Error('corrupt fixture shard');
      for(const [id,node] of decodeFlopShard(b,shard,manifest)) nodes.set(id,node);
    }
  },120_000);
  afterAll(()=>nodes.clear());

  it('bounds every binary shard and rejects malformed headers, rows and metadata',()=>{
    expect(nodes.size).toBe(manifest.treeNodes);
    expect(manifest.shards.every(s=>s.bytes<=65536)).toBe(true);
    const s=manifest.shards.at(-1)!, b=readFileSync(path.join(directory,`${s.sha256}.bin`));
    const corrupt=Buffer.from(b);corrupt[0]=0;
    expect(()=>decodeFlopShard(corrupt,s,manifest)).toThrow();
    expect(()=>decodeFlopShard(b.subarray(0,b.length-1),s,manifest)).toThrow();
    expect(()=>validateFlopManifest({...manifest,root:manifest.treeNodes})).toThrow();
    expect(()=>validateFlopManifest({...manifest,shards:manifest.shards.slice(1)})).toThrow();
    expect(()=>validateFlopManifest({...manifest,verification:{...manifest.verification,accepted:false}})).toThrow();
  });

  it('deals every compatible private pair at the exact midpoint of its declared joint-prior interval',()=>{
    const deals:Array<{a:number;b:number;weight:number}>=[];
    for(const [a,wa]of manifest.ranges[0])for(const [b,wb]of manifest.ranges[1]){
      if(!spotCombo(a).some(c=>spotCombo(b).includes(c)))deals.push({a,b,weight:wa*wb});
    }
    expect(deals.length).toBe(manifest.verification.compatibleDeals);
    const total=deals.reduce((sum,deal)=>sum+deal.weight,0);
    const inputSpot={input:manifest.input,ranges:manifest.ranges,rootNodeId:String(manifest.root)} as Parameters<typeof startSpot>[0];
    let cumulative=0;
    for(const {a,b,weight}of deals){
      // This exhausts the categorical intervals, not a noisy frequency test.
      const midpoint=(cumulative+weight/2)/total;
      const {state}=startSpot(inputSpot,entry.sha256,'big-blind',()=>midpoint);
      expect(state.holeCards['button-small-blind']).toEqual(spotCombo(a));
      expect(state.holeCards['big-blind']).toEqual(spotCombo(b));
      expect(new Set([...state.board,...Object.values(state.holeCards).flat(),...state.deck]).size).toBe(52);
      expect(state.modelVersion).toBe(entry.sha256);
      cumulative+=weight;
    }
  });

  it('loads lazily, preserves a failed pending action, retries without applying it twice, and plays all streets',async()=>{
    const calls:string[]=[];let fail=false;
    const fetcher=vi.spyOn(globalThis,'fetch').mockImplementation(async(url)=>{
      calls.push(String(url));if(fail){fail=false;return new Response('',{status:503});}
      return new Response(readFileSync(path.join(process.cwd(),'public',String(url))));
    });
    try {
      const spot=await loadSolvedSpot(entry), first=startSpot(spot,entry.sha256,'big-blind',seededRandom(17));
      expect(calls.length).toBe(2); // manifest + root shard, not 1,957 shards.
      expect(spotActions(spot,first)).toEqual(spotActions(spot,{...first,state:{...first.state,deck:[...first.state.deck].reverse()}}));
      const root=nodes.get(manifest.root)!;
      const remote=root.edges.find(e=>Math.floor(e.child/128)!==Math.floor(manifest.root/128))!;
      expect(remote).toBeDefined();
      const pending=beginSpotAction(spot,first,remote.action!.id);
      const saved=JSON.stringify(pending.state);fail=true;
      await expect(prepareSpotSession(spot,pending)).rejects.toThrow('retry');
      const resumed=await prepareSpotSession(spot,pending);
      expect(JSON.stringify(resumed.state)).toBe(saved);
      expect(resumed.state.actionHistory.length).toBe(1);
      let current=await prepareSpotSession(spot,startSpot(spot,entry.sha256,'big-blind',seededRandom(22)));
      const streets=new Set<string>();
      while(!current.state.terminal){
        streets.add(current.state.street);const choices=spotActions(spot,current);
        const check=choices.find(a=>a.kind==='check');expect(check).toBeDefined();
        current=await prepareSpotSession(spot,beginSpotAction(spot,current,check!.id));
      }
      expect([...streets]).toEqual(['flop','turn','river']);
      expect(current.nodeId).toBeNull();expect(current.state.result?.reason).toBe('showdown');
      expect(new Set([...current.state.board,...Object.values(current.state.holeCards).flat()]).size).toBe(9);
      expect(current.state.stacksBb['big-blind']+current.state.stacksBb['button-small-blind']).toBe(manifest.input.depthBb*2);
      expect(calls.length).toBeLessThan(30);
    } finally {fetcher.mockRestore();}
  });

  it('preserves non-all-in pot raises and later streets whenever the starting stacks permit them',async()=>{
    const fetcher=vi.spyOn(globalThis,'fetch').mockImplementation(async url=>
      new Response(readFileSync(path.join(process.cwd(),'public',String(url)))));
    try{
      const spot=await loadSolvedSpot(entry);
      const start=startSpot(spot,entry.sha256,'big-blind',seededRandom(7));
      expect(spot.input.betPotFractions).toEqual([.5,1]);
      expect(spot.input.raisePotFractions).toEqual([1]);
      const half=spotActions(spot,start).find(a=>a.kind==='bet'&&a.amountToBb===spot.input.potBb/2)!;
      expect(half).toBeDefined();
      const facing=await prepareSpotSession(spot,beginSpotAction(spot,start,half.id));
      const raises=spotActions(spot,facing).filter(a=>a.kind==='raise');
      // After a half-pot bet, a pot raise targets 2.5P. Starting chips behind
      // are D - 0.5P, so it is non-all-in precisely when D > 3P.
      const canRaise=spot.input.depthBb>3*spot.input.potBb+1e-8;
      expect(raises.length).toBe(canRaise?1:0);
      if(!canRaise)return;
      expect(raises[0].amountToBb).toBeCloseTo(spot.input.potBb*2.5,8);
      const raised=await prepareSpotSession(spot,beginSpotAction(spot,facing,raises[0].id));
      const call=spotActions(spot,raised).find(a=>a.kind==='call')!;
      expect(call).toBeDefined();
      let current=await prepareSpotSession(spot,beginSpotAction(spot,raised,call.id));
      expect(current.state.street).toBe('turn');
      expect(current.state.actionHistory).toHaveLength(3);
      expect(current.state.potBb).toBeCloseTo(spot.input.potBb*6,8);
      for(const seat of SPOT_SEATS)expect(current.state.stacksBb[seat]).toBeCloseTo(spot.input.depthBb-3*spot.input.potBb,8);
      while(!current.state.terminal){
        const check=spotActions(spot,current).find(a=>a.kind==='check')!;
        expect(check).toBeDefined();
        current=await prepareSpotSession(spot,beginSpotAction(spot,current,check.id));
      }
      expect(current.state.result?.reason).toBe('showdown');
      expect(current.state.board).toHaveLength(5);
      expect(current.state.stacksBb['big-blind']+current.state.stacksBb['button-small-blind']).toBeCloseTo(spot.input.depthBb*2,8);
    }finally{fetcher.mockRestore();}
  });

  it('reproduces every available EV and both whole-flop information-set responses in TypeScript',()=>{
    // Compute showdown ranks once per holding and ordered runout.
    // Index 0 is the flop, 1..52 are turns, then ordered turn/river pairs.
    // NaN marks a card collision, distinct from a tie at zero equity.
    const hands = manifest.ranges.map(range => range.map(([combo]) => spotCombo(combo)));
    const indices = manifest.ranges.map(range => new Map(range.map(([key], i) => [key, i])));
    const [n0, n1] = hands.map(range => range.length);
    const pairs = n0 * n1;
    const board = manifest.input.board;
    const deck = Array.from({length: 52}, (_, c) => c).filter(c => !board.includes(c));
    const riverIndex = (turn: number, river: number) => 53 + 52 * turn + river;
    const boardCount = 53 + 52 * 52;
    const scores = hands.map(range => range.map(hole => {
      const result = new Float64Array(boardCount).fill(NaN);
      for (const turn of deck) for (const river of deck) {
        if (turn === river || hole.includes(turn) || hole.includes(river)) continue;
        const rank = evaluate([...board, turn, river, ...hole]);
        if (!Number.isFinite(rank)) throw Error('invalid rank');
        result[riverIndex(turn, river)] = rank;
      }
      return result;
    }));
    const equity = new Float64Array(boardCount * pairs).fill(NaN);
    const compatible = hands.map(range => range.map(() => [] as number[]));
    let joint = 0, deals = 0, outcomes = 0;
    for (let i = 0; i < n0; i++) {
      const a = hands[0][i];
      let mass = 0;
      for (let j = 0; j < n1; j++) {
        const b = hands[1][j];
        if (a.some(card => b.includes(card))) continue;
        compatible[0][i].push(j);
        compatible[1][j].push(i);
        mass += manifest.ranges[1][j][1];
        deals++;
        const pair = i * n1 + j;
        let sum = 0, count = 0;
        for (const turn of deck) {
          if (a.includes(turn) || b.includes(turn)) continue;
          let turnSum = 0, rivers = 0;
          for (const river of deck) {
            if (turn === river || a.includes(river) || b.includes(river)) continue;
            const key = riverIndex(turn, river);
            const value = Math.sign(scores[0][i][key] - scores[1][j][key]);
            if (!Number.isFinite(value)) throw Error('missing showdown rank');
            equity[key * pairs + pair] = value;
            turnSum += value;
            rivers++;
            if (turn < river) {
              sum += value;
              count++;
            }
          }
          if (rivers !== 44) throw Error('turn runout count');
          equity[(1 + turn) * pairs + pair] = turnSum / rivers;
          outcomes += rivers;
        }
        if (count !== 990) throw Error('flop runout count');
        equity[pair] = sum / count;
      }
      joint += manifest.ranges[0][i][1] * mass;
    }
    expect(deals).toBe(manifest.verification.compatibleDeals);
    expect(outcomes).toBe(manifest.verification.riverOutcomes);

    // One public traversal. Each hand's value includes only the other
    // seat's reach. Never condition the maximizing action on the other hand.
    const vectors = () => hands.map(range => new Float64Array(range.length));
    const frame = () => ({reach: vectors(), profile: vectors(), best: vectors(), mass: vectors()});
    const stack = [frame()];
    let error = 0, checked = 0, rows = 0;
    function walk(id: number, depth: number) {
      const node = nodes.get(id)!;
      const {reach, profile, best, mass} = stack[depth];
      for (let p = 0; p < 2; p++) {
        profile[p].fill(0);
        best[p].fill(0);
      }
      if (node.tag < 2) {
        const [x, y] = node.investedBb;
        const board = node.board;
        const offset = pairs * (board.length === 3 ? 0 : board.length === 4
          ? 1 + board[3] : riverIndex(board[3], board[4]));
        for (let i = 0; i < n0; i++) {
          for (let j = 0; j < n1; j++) {
            const e = equity[offset + i * n1 + j];
            if (Number.isNaN(e)) continue;
            const payoff = node.tag === 0 ? (node.actor === 0 ? y : -x) : e * (x + y) / 2 + (y - x) / 2;
            profile[0][i] += reach[1][j] * payoff;
            profile[1][j] -= reach[0][i] * payoff;
          }
        }
        best[0].set(profile[0]);
        best[1].set(profile[1]);
        return;
      }

      // Reuse scratch only after consuming the previous child's values.
      const child = stack[depth + 1] ??= frame();
      if (node.tag === 2) {
        for (const edge of node.edges) {
          for (let p = 0; p < 2; p++) for (let h = 0; h < hands[p].length; h++) {
            child.reach[p][h] = hands[p][h].includes(edge.card!) ? 0 : reach[p][h] / (48 - node.board.length);
          }
          walk(edge.child, depth + 1);
          for (let p = 0; p < 2; p++) for (let h = 0; h < hands[p].length; h++) {
            if (hands[p][h].includes(edge.card!)) continue;
            profile[p][h] += child.profile[p][h];
            best[p][h] += child.best[p][h];
          }
        }
        return;
      }

      const actor = node.actor, other = 1 - actor;
      for (const row of node.rows) {
        const h = indices[actor].get(row.combo)!;
        let total = 0;
        for (const k of compatible[actor][h]) total += reach[other][k];
        mass[actor][h] = total;
        if ((total > 0) !== (row.evBb !== null)) throw Error('EV availability disagrees with reachable mass');
        if (total > 0) rows++;
        best[actor][h] = -Infinity;
      }
      for (let a = 0; a < node.edges.length; a++) {
        child.reach[other].set(reach[other]);
        child.reach[actor].fill(0);
        for (const row of node.rows) {
          const h = indices[actor].get(row.combo)!;
          child.reach[actor][h] = reach[actor][h] * row.probabilities[a];
        }
        walk(node.edges[a].child, depth + 1);
        for (let k = 0; k < hands[other].length; k++) {
          profile[other][k] += child.profile[other][k];
          best[other][k] += child.best[other][k];
        }
        for (const row of node.rows) {
          const h = indices[actor].get(row.combo)!;
          const value = child.profile[actor][h];
          profile[actor][h] += value * row.probabilities[a];
          best[actor][h] = Math.max(best[actor][h], child.best[actor][h]);
          if (mass[actor][h] > 0) {
            checked++;
            error = Math.max(error, Math.abs(value / mass[actor][h] - row.evBb![a]));
          }
        }
      }
    }
    for (let p = 0; p < 2; p++) stack[0].reach[p].set(manifest.ranges[p].map(([,w]) => w));
    walk(manifest.root, 0);
    const total = (values: Float64Array, p: number) =>
      values.reduce((sum, value, h) => sum + manifest.ranges[p][h][1] * value, 0);
    const profile = stack[0].profile.map(total);
    const best = stack[0].best.map(total);
    for(let p=0;p<2;p++){
      expect(profile[p]/joint).toBeCloseTo(manifest.verification.profileValueBb[p],8);
      expect(best[p]/joint).toBeCloseTo(manifest.verification.bestResponseValueBb[p],8);
    }
    // Count the exported rows independently of the traversal without
    // materializing another array of millions of row references.
    let available = 0, actions = 0;
    for (const node of nodes.values()) for (const row of node.rows) {
      if (row.evBb !== null) {
        available++;
        actions += row.evBb.length;
      }
    }
    expect(rows).toBe(available);
    expect(checked).toBe(actions);
    expect(error).toBeLessThan(.0001);expect((best[0]+best[1]-profile[0]-profile[1])/joint).toBeLessThan(.05);
  },120_000);

  it('checks all public betting branches against the independent shared hand engine',()=>{
    const inputSpot={input:manifest.input,ranges:manifest.ranges,rootNodeId:String(manifest.root)} as Parameters<typeof startSpot>[0];
    const seen=new Set<number>();
    function witness(state:HandState,board:number[]):HandState {
      for(const [a]of manifest.ranges[0])for(const [b]of manifest.ranges[1]){
        const holes=[spotCombo(a),spotCombo(b)],known=[...board,...holes.flat()];
        if(new Set(known).size!==known.length)continue;
        return {...state,board,holeCards:{'button-small-blind':holes[0],'big-blind':holes[1]},deck:Array.from({length:52},(_,c)=>c).filter(c=>!known.includes(c))};
      }
      throw Error('no legal structural witness');
    }
    function walk(id:number,state:HandState){
      if(seen.has(id))throw Error('decision history merged');seen.add(id);
      const node=nodes.get(id)!;
      for(let p=0;p<2;p++)if(Math.abs(state.totalCommittedBb[SPOT_SEATS[p]]-node.investedBb[p])>1e-7)throw Error('commitment mismatch');
      if(node.tag<2){
        if(!state.terminal||state.result?.reason!==(node.tag===0?'fold':'showdown'))throw Error('wrong terminal');
        if(Math.abs(state.stacksBb['big-blind']+state.stacksBb['button-small-blind']-manifest.input.depthBb*2)>1e-7)throw Error('lost chips');return;
      }
      for(let p=0;p<2;p++)if(Math.abs(state.streetBetsBb[SPOT_SEATS[p]]-node.streetBetsBb[p])>1e-7)throw Error('street accounting');
      if(node.tag===2){
        for(const edge of node.edges){const board=[...node.board,edge.card!];const next=witness(state,board);
          walk(edge.child,{...next,street:board.length===4?'turn':'river',toAct:'big-blind',pendingActors:['big-blind','button-small-blind'],lastFullRaiseBb:1,raiseReopened:true});}
      } else {
        if(state.toAct!==SPOT_SEATS[node.actor]||JSON.stringify(state.board)!==JSON.stringify(node.board))throw Error('wrong public state');
        for(const edge of node.edges){const child=nodes.get(edge.child)!;
          const next=applyAction(state,edge.action!,child.tag===2?{onRoundComplete:s=>s}:{});walk(edge.child,next);}
      }
    }
    walk(manifest.root,startSpot(inputSpot,entry.sha256,'big-blind',seededRandom(7)).state);
    expect(seen.size).toBe(manifest.treeNodes);
  },120_000);
});
