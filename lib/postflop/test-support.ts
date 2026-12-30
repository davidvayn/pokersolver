/** Synthetic, check-only transport fixtures. Never used as a solving policy. */
import { initialRiverDraft, riverGame } from './study';
import { buildExpandedGame } from './expansion';
import type { ExpandedAudit, PostflopGameSpec, RiverOptions, RiverRuntime, RiverSnapshot, RiverView } from './types';
export const testKey = 'a'.repeat(64), testStrategyKey = 'b'.repeat(64);
export const testOptions: RiverOptions = { targetPotFraction: 0.005, memoryBudgetBytes: 536870912 };
export const testRuntime: RiverRuntime = { elapsedMs: 1, allocatorPeakBytes: 1024, wasmMemoryBytes: 65536 };
export function testGame(board = [0,5,10,23,28]): PostflopGameSpec {
  return riverGame({ ...initialRiverDraft, board, oopRange:'AsAh', ipRange:'KsKh', allIn:false, oopBet:'',ipBet:'',turnOopBet:'',turnIpBet:'',flopOopBet:'',flopIpBet:'' });
}
export function testSnapshot(game = testGame(), options = testOptions): RiverSnapshot {
  const pot = (game.potBeforeStreet+game.streetBets[0]+game.streetBets[1])/game.unitsPerBb;
  return { schemaVersion:1, algorithm:'exact-river-dcfr-1.5-0-2-f64-v1',layout:'test-only',gameKey:testKey,strategyKey:testStrategyKey,iterations:32,nodes:6,geometryNodes:6,boardContexts:1,boardKernels:1,comboActionCells:2,estimatedPeakBytes:1024,evBasis:'incremental-from-study-root',
    quality:{profileValueBb:[pot/2,pot/2],bestResponseValueBb:[pot/2+0.005,pot/2+0.005],responseGainBb:[0.005,0.005],nashConvBb:0.01,exploitabilityBb:0.005,startingPotBb:pot,requestedTargetBb:pot*options.targetPotFraction,requestedPotFraction:options.targetPotFraction,attainedPotFraction:0.01/pot,probabilityResidual:0,conservationResidualBb:0,qualified:0.01<=pot*options.targetPotFraction} };
}
export function testExpandedAudit(game = testGame(), base = testSnapshot(game)): {
  audit: ExpandedAudit;
  expandedSnapshot: RiverSnapshot;
  combinedEstimatedPeakBytes: number;
  runtime: RiverRuntime;
} {
  const expandedSnapshot = { ...base, gameKey: 'c'.repeat(64), strategyKey: 'd'.repeat(64) };
  const { quality } = base;
  const audit: ExpandedAudit = {
    baseGameKey: base.gameKey, baseStrategyKey: base.strategyKey,
    expandedGameKey: expandedSnapshot.gameKey, expandedStrategyKey: expandedSnapshot.strategyKey,
    startingPotBb: quality.startingPotBb,
    profileValueBb: [...quality.profileValueBb], restrictedBestResponseValueBb: [...quality.bestResponseValueBb],
    expandedBestResponseValueBb: [quality.bestResponseValueBb[0] + 0.1, quality.bestResponseValueBb[1] + 0.1],
    restrictedNashConvBb: quality.nashConvBb, expandedNashConvBb: quality.nashConvBb + 0.2,
    expandedExploitabilityBb: (quality.nashConvBb + 0.2) / 2,
    responseGainBb: [quality.responseGainBb[0] + 0.1, quality.responseGainBb[1] + 0.1],
    addedResponseGainBb: [0.1, 0.1],
    candidates: buildExpandedGame(game).actions.map(({ path, actor, actionId, target }) => ({
      path, actor, actionId, wagerTargetChips: target, gainBb: 0.1,
    })),
  };
  return { audit, expandedSnapshot, combinedEstimatedPeakBytes: 2048, runtime: testRuntime };
}
export function testView(game = testGame(), path: string[] = []): RiverView {
  const board = [...game.board.slice(0,3).sort((a,b)=>a-b),...game.board.slice(3),...path.filter(id=>id.startsWith('card:')).map(id=>Number(id.slice(5)))];
  const lastCard = path.findLastIndex(id=>id.startsWith('card:'));
  const closed = path.length-lastCard-1 === 2;
  const phase = closed ? board.length===5?'showdown':'chance' : 'decision';
  const toAct = phase==='decision' ? (path.length-lastCard-1)%2 as 0|1 : null;
  const pot=(game.potBeforeStreet+game.streetBets[0]+game.streetBets[1])/game.unitsPerBb;
  const eligible = (p:number) => game.ranges[p].filter(r=>r.weight>0 && !board.some(c=>{
    const hi=Math.floor((1+Math.sqrt(1+8*r.comboKey))/2); return c===hi || c===r.comboKey-hi*(hi-1)/2;
  }));
  const cards=Array.from({length:52},(_,i)=>i).filter(c=>!board.includes(c));
  return { gameKey:testKey,strategyKey:testStrategyKey,path:[...path],nodeId:path.length,
    state:{board,potBeforeStreet:game.potBeforeStreet,stacks:[...game.stacks],streetBets:[...game.streetBets],toAct,acted:[false,false],lastFullRaise:game.lastFullRaise,raises:0,phase,winner:null},
    actions:phase==='decision'?[{id:'check',kind:'check',target:null,allIn:false}]:[],
    rows:toAct===null?[]:eligible(toAct).map(r=>({comboKey:r.comboKey,posteriorWeight:1/eligible(toAct).length,probabilities:[1],actionEvBb:[pot/2],policyEvBb:pot/2})),
    reachProbability:1,zeroReach:false,terminalValueBb:phase==='showdown'?[pot/2,pot/2]:null,
    chanceCards:phase==='chance'?cards.map(card=>({card,probability:1/cards.length})):[],
  };
}
