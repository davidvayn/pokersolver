import { afterEach, describe, expect, it, vi } from 'vitest';
import { RiverClient, type RiverUpdate } from './client';
import { testGame, testKey, testOptions, testRuntime, testSnapshot, testView } from './test-support';
import type { RiverResponse } from './types';
function setup() {
  const ports: Array<Worker & { postMessage: ReturnType<typeof vi.fn>; terminate: ReturnType<typeof vi.fn> }> = [];
  const client = new RiverClient(() => { const port = { onmessage:null,onerror:null,onmessageerror:null,postMessage:vi.fn(),terminate:vi.fn() } as unknown as (typeof ports)[number];ports.push(port);return port; });
  const events:RiverUpdate[]=[];
  const start=()=>client.start(testGame(),testOptions,e=>events.push(e));
  const send=(value:object,index=ports.length-1)=>ports[index].onmessage?.call(ports[index],{data:{schemaVersion:1,jobId:ports[index].postMessage.mock.calls[0][0].jobId,gameKey:testKey,...value}} as MessageEvent);
  const complete=()=>send({kind:'complete',snapshot:testSnapshot(),view:testView(),runtime:testRuntime});
  return {client,events,ports,start,send,complete};
}
afterEach(()=>vi.useRealTimers());
describe('postflop worker lifecycle and fail-closed decoding',()=>{
  it('accepts the explicitly requested quick tolerance without changing identity checks',()=>{
    const f=setup(), options={...testOptions,targetPotFraction:0.02};
    f.client.start(testGame(),options,e=>f.events.push(e));
    f.send({kind:'complete',snapshot:testSnapshot(testGame(),options),view:testView(),runtime:testRuntime});
    expect(f.events.at(-1)?.kind).toBe('complete');f.client.dispose();
  });
  it('validates intermediate quality without allowing an unqualified strategy to be served', () => {
    const { quality } = testSnapshot();
    const pot = quality.startingPotBb;
    const checkpoint = {
      gameKey: testKey, iterations: 8,
      quality: { ...quality, qualified: false, nashConvBb: 0.2, exploitabilityBb: 0.1,
        attainedPotFraction: 0.2 / pot, responseGainBb: [0.1, 0.1],
        bestResponseValueBb: quality.profileValueBb.map(v => v + 0.1) },
    };
    const progress = { kind: 'progress', iterations: 8, snapshot: checkpoint, runtime: testRuntime };
    const f = setup();
    f.start();
    f.send(progress);
    expect(f.events.at(-1)?.kind).toBe('progress');
    expect(() => f.client.view([])).toThrow();
    f.complete();
    expect(f.events.at(-1)?.kind).toBe('complete');
    for (const patch of [{ gameKey: 'f'.repeat(64) }, { iterations: 7 }, { strategyKey: testKey },
      { quality }, { quality: { ...checkpoint.quality, requestedPotFraction: 0.02 } }]) {
      f.start();
      f.send({ ...progress, snapshot: { ...checkpoint, ...patch } });
      expect(f.events.at(-1)?.kind).toBe('error');
    }
    f.client.dispose();
  });
  it('warns without cancelling or relaxing the requested target',()=>{
    vi.useFakeTimers();const f=setup();f.start();vi.advanceTimersByTime(10001);
    expect(f.events.at(-1)?.kind).toBe('overrun');expect(f.ports[0].terminate).not.toHaveBeenCalled();
    f.complete();expect(f.events.at(-1)?.kind).toBe('complete');vi.advanceTimersByTime(20000);expect(f.events.at(-1)?.kind).toBe('complete');f.client.dispose();
  });
  it('terminates replacement/cancel/dispose and rejects stale jobs',()=>{
    vi.useFakeTimers();const f=setup();f.start();f.start();expect(f.ports[0].terminate).toHaveBeenCalledOnce();
    const count=f.events.length;f.send({kind:'progress'},0);f.send({jobId:9999,kind:'progress'});expect(f.events).toHaveLength(count);
    f.client.cancel();expect(f.ports[1].terminate).toHaveBeenCalledOnce();expect(f.events.at(-1)?.kind).toBe('cancelled');
    f.start();const size=f.events.length;f.client.dispose();vi.advanceTimersByTime(20000);expect(f.events).toHaveLength(size);expect(f.ports[2].terminate).toHaveBeenCalledOnce();
  });
  const broken:Record<string,(m:Extract<RiverResponse,{kind:'complete'}>)=>void>={
    'missing snapshot':m=>{delete (m as Partial<typeof m>).snapshot;},
    'unqualified':m=>{m.snapshot.quality.qualified=false;},
    'looser target':m=>{m.snapshot.quality.requestedPotFraction=0.01;},
    'corrupt quality':m=>{m.snapshot.quality.nashConvBb=Infinity;},
    'wrong game':m=>{m.gameKey='bad';},
    'wrong strategy':m=>{m.view.strategyKey='c'.repeat(64);},
    'wrong root path':m=>{m.view.path=['check'];},
    'missing rows':m=>{m.view.rows=[];},
    'duplicate combo':m=>{m.view.rows.push(m.view.rows[0]);},
    'invalid frequency':m=>{m.view.rows[0].probabilities=[-1];},
    'missing action value':m=>{m.view.rows[0].actionEvBb=[];},
    'nonfinite EV':m=>{m.view.rows[0].policyEvBb=NaN;},
    'wrong board':m=>{m.view.state.board[0]=1;},
    'lost chips':m=>{m.view.state.stacks[0]--;},
    'invalid actor':m=>{m.view.state.toAct=null;},
    'missing runtime':m=>{delete (m as Partial<typeof m>).runtime;},
    'invalid compute lanes':m=>{m.runtime.computeThreads=3 as 4;},
    'invalid residual':m=>{m.snapshot.quality.probabilityResidual=0.1;},
    'over-budget result':m=>{m.snapshot.estimatedPeakBytes=3_000_000_000;},
  };
  it.each(Object.entries(broken))('rejects %s without rendering guessed data',(_,mutate)=>{
    const f=setup();f.start();const m:Extract<RiverResponse,{kind:'complete'}>={schemaVersion:1,kind:'complete',jobId:1,gameKey:testKey,snapshot:testSnapshot(),view:testView(),runtime:{...testRuntime}};mutate(m);
    f.send({...m,jobId:f.ports[0].postMessage.mock.calls[0][0].jobId});expect(f.events.at(-1)?.kind).toBe('error');expect(f.ports[0].terminate).toHaveBeenCalledOnce();f.client.dispose();
  });
  it('pins requested paths and rejects unexpected rewinds unless restoring',()=>{
    const f=setup();expect(()=>f.client.view([])).toThrow();f.start();f.complete();f.client.view(['check']);f.client.view([]);
    const count=f.events.length;f.send({kind:'view',requestId:1,view:testView(testGame(),['check'])});expect(f.events).toHaveLength(count);
    f.send({kind:'view',requestId:2,view:testView()});expect(f.events.at(-1)?.kind).toBe('view');
    f.client.view(['check']);f.send({kind:'view',requestId:3,view:testView()});expect(f.events.at(-1)?.kind).toBe('error');expect(f.ports[0].terminate).toHaveBeenCalledOnce();
    f.start();f.complete();f.client.view(['check','check','card:1'],true);f.send({kind:'view',requestId:1,view:testView(testGame(),['check','check']),review:testView(testGame(),['check'])});expect(f.events.at(-1)?.kind).toBe('view');f.client.dispose();
  });
  it('ignores duplicate completion/progress and keeps recoverable line errors pinned',()=>{
    const f=setup();f.start();f.complete();const count=f.events.length;f.complete();f.send({kind:'progress'});expect(f.events).toHaveLength(count);
    f.client.view(['check']);f.send({kind:'error',requestId:1,message:'action: off tree'});expect(f.ports[0].terminate).not.toHaveBeenCalled();
    f.client.view([]);f.send({kind:'view',requestId:2,view:testView()});expect(f.events.at(-1)?.kind).toBe('view');f.client.dispose();
  });
  it('fails on decode/crash/postMessage/factory failures and permits a new job',()=>{
    const f=setup();f.start();f.ports[0].onmessageerror?.call(f.ports[0],{} as MessageEvent);expect(f.events.at(-1)?.kind).toBe('error');
    f.start();f.ports[1].onerror?.call(f.ports[1],{preventDefault:vi.fn(),message:'crash'} as unknown as ErrorEvent);expect(f.events.at(-1)?.kind).toBe('error');
    f.start();f.complete();f.ports[2].postMessage.mockImplementation(()=>{throw Error('clone');});f.client.view([]);expect(f.events.at(-1)?.kind).toBe('error');expect(f.ports[2].terminate).toHaveBeenCalledOnce();
    const c=new RiverClient(()=>{throw Error('missing worker');});const events:RiverUpdate[]=[];c.start(testGame(),testOptions,e=>events.push(e));expect(events.at(-1)?.kind).toBe('error');c.dispose();f.client.dispose();
  });
  it('rejects unreadable current messages and backwards progress',()=>{
    for(const bad of [{jobId:undefined},{schemaVersion:9},{kind:'view',requestId:999}]){const f=setup();f.start();f.send(bad);expect(f.events.at(-1)?.kind).toBe('error');f.client.dispose();}
    const f=setup();f.start();f.send({kind:'progress',iterations:8,snapshot:null,runtime:testRuntime});f.send({kind:'progress',iterations:7,snapshot:null,runtime:testRuntime});expect(f.events.at(-1)?.kind).toBe('error');f.client.dispose();
  });
});
