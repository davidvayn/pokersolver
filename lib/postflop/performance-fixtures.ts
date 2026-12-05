/** Named smaller pilots are never substitutions for the frozen M0 workload. */
import { benchmarkGame } from './fixtures';
import benchmark from '@/data/postflop/benchmark-v1.json';
import type { PostflopGameSpec } from './types';

export function flopPilot(id: string): PostflopGameSpec {
  if (id === 'flop-stress-facing-short') return benchmarkGame(id);
  if (id !== 'narrow-open' && id !== 'broad-open') throw new Error('Unknown explicit flop pilot');
  const game = benchmarkGame(id === 'narrow-open' ? 'flop-rainbow' : 'flop-two-tone');
  game.potBeforeStreet = 10000; game.stacks = [10000,10000];
  game.ranges = [game.ranges[0],structuredClone(game.ranges[0])];
  game.betting.maxRaises = 1;
  for (const grid of game.betting.streets) {
    grid.bets = [[{kind:'pot',basisPoints:5000}],[{kind:'pot',basisPoints:5000}]];
    grid.raises = [[{kind:'pot',basisPoints:10000}],[{kind:'pot',basisPoints:10000}]];
  }
  return game;
}
export function performanceFixtures() {
  return [
    ...benchmark.cases.map(({id})=>({id,frozen:true,game:benchmarkGame(id)})),
    ...['narrow-open','broad-open'].map(id=>({id,frozen:false,game:flopPilot(id)})),
  ];
}
