import { readFileSync } from 'node:fs';
import { beforeAll, describe, expect, it, vi } from 'vitest';
import * as wasm from './pkg/postflop_core.js';
import { exactRange, initialRiverDraft, riverGame, riverStrategy } from './study';
import { restoreStudyLine, reviewStudyLine } from './restore';
import { validateSnapshot, validateView } from './protocol';
import { testGame, testOptions } from './test-support';
import { FrozenViews } from './frozen-views';
import type { RiverSnapshot, RiverView } from './types';

describe.runIf(process.env.POSTFLOP_CORE_PARITY==='1')('real WASM study workflow (no old model)',()=>{
  beforeAll(()=>wasm.initSync({module:readFileSync('lib/postflop/pkg/postflop_core_bg.wasm')}));
  it.each([3,4,5])('decodes %i-card roots, restores branches and finds the right review board',count=>{
    const game=testGame([0,5,10,23,28].slice(0,count)),s=new wasm.RiverSession(JSON.stringify({game}));
    try {
      s.step(1);const snapshot:RiverSnapshot=JSON.parse(s.check());validateSnapshot(snapshot,game,testOptions,true);
      const read=(path:string[]):RiverView=>JSON.parse(s.view(snapshot.strategyKey,JSON.stringify(path)));
      let path:string[]=[];
      for(let i=0;i<10;i++){
        const view=read(path);validateView(view,game,snapshot,path);
        const review=reviewStudyLine(read,view,null);
        if(review){validateView(review,game,snapshot,view.path.slice(0,review.path.length));expect(review.state.phase).toBe('decision');}
        if(view.state.phase==='showdown')break;
        path.push(view.state.phase==='chance'?`card:${view.chanceCards[0].card}`:'check');
      }
      expect(read(path).state.phase).toBe('showdown');
      const kept=restoreStudyLine(read,[...path,'wager:999999'],true);expect(kept.path).toEqual(path);
      if(count<5){const index=path.findIndex(id=>id.startsWith('card:'));const chance=read(path.slice(0,index));const changed=[...path];changed[index]=`card:${chance.chanceCards.find(c=>c.card!==Number(path[index].slice(5))&&!path.includes(`card:${c.card}`))!.card}`;expect(restoreStudyLine(read,changed,true).path).toEqual(changed);}
    }finally{s.free();}
  });
  it.each(['50','100'])('accepts arbitrary %sbb stacks and explicit minimum/raise limits without a manifest',stack=>{
    const game=riverGame({...initialRiverDraft,oopStack:stack,ipStack:stack,oopRange:'AsAh',ipRange:'KsKh',board:[0,5,10,23,28],oopBet:'',ipBet:'',allIn:false,minBet:'0.25',lastFullRaise:'0.25',maxRaises:''});
    expect(game.betting.minBet).toBe(250);expect(game.betting.maxRaises).toBeNull();
    const s=new wasm.RiverSession(JSON.stringify({game}));try{s.step(1);const snapshot=JSON.parse(s.check());validateSnapshot(snapshot,game,testOptions,true);validateView(JSON.parse(s.view(snapshot.strategyKey,'[]')),game,snapshot,[]);}finally{s.free();}
  });
  it('keeps full-support combo inspection active instead of treating sub-0.1% posterior mass as absent',()=>{
    const game=testGame();game.ranges=[exactRange('random'),exactRange('random')];
    const s=new wasm.RiverSession(JSON.stringify({game}));try{s.step(1);const snapshot=JSON.parse(s.check()),view=JSON.parse(s.view(snapshot.strategyKey,'[]'));validateView(view,game,snapshot,[]);const display=riverStrategy(view);expect(view.rows.length).toBe(1081);expect(display.rows.find(r=>r.class==='AA')?.combos_data?.every(c=>c.weight>0.99)).toBe(true);}finally{s.free();}
  });
  it('reuses exact pinned chance/action histories without another WASM evaluation',()=>{
    const game=testGame([0,5,10]),s=new wasm.RiverSession(JSON.stringify({game}));
    try {
      s.step(1);const snapshot:RiverSnapshot=JSON.parse(s.check());
      const source=vi.fn((key:string,path:string)=>s.view(key,path));
      const cache=new FrozenViews(snapshot.gameKey,snapshot.strategyKey,source,8*1024*1024);
      const paths=[[],['check'],['check','check'],['check','check','card:1'],['check','check','card:2']];
      for(const path of paths) {
        const view=cache.read(snapshot.strategyKey,path);validateView(view,game,snapshot,path);
        expect(view).toEqual(JSON.parse(s.view(snapshot.strategyKey,JSON.stringify(path))));
      }
      for(const path of paths.toReversed()) cache.read(snapshot.strategyKey,path);
      expect(source).toHaveBeenCalledTimes(paths.length);
      expect(()=>cache.read('wrong-policy',[])).toThrow(/strategy-key/);
    }finally{s.free();}
  });
});
