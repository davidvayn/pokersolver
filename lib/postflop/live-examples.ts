import { parseBoard } from '@/lib/cards';
import type { BettingMenu } from './menus';
import { fastFlopExample, type RiverDraft, type StudyStreet } from './study';

interface LivePracticeExample {
  id: string;
  label: string;
  description: string;
  street: StudyStreet;
  menu: BettingMenu;
  draft: () => RiverDraft;
}

export const LIVE_PRACTICE_TARGET = 0.005;
export const LIVE_PRACTICE_MEMORY_BYTES = 1024 ** 3;

function compactExample(): RiverDraft {
  return {
    ...fastFlopExample(),
    flopOopBet: '50%', flopIpBet: '50%', flopOopRaise: '', flopIpRaise: '',
    turnOopBet: '75%', turnIpBet: '75%', turnOopRaise: '', turnIpRaise: '',
    oopBet: '75%', ipBet: '75%', oopRaise: '', ipRaise: '', maxRaises: '0',
  };
}

export const LIVE_PRACTICE_EXAMPLES = [
  {
    id: 'flop', label: '13 BB flop', description: 'Ace-high rainbow',
    street: 'flop', menu: 'raise', draft: fastFlopExample,
  },
  {
    id: 'turn', label: '25 BB turn', description: 'Connected board with a flush draw',
    street: 'turn', menu: 'original',
    draft: () => ({
      ...compactExample(), board: parseBoard('Kd 9d 6c Tc'),
      pot: '12', oopStack: '25', ipStack: '25',
      oopRange: 'QsJs,KhKc:0.7,AdQd:0.55,9h8h:0.35',
      ipRange: '8s7s,Ts9s:0.75,JdTd:0.6,AsKs:0.4',
    }),
  },
  {
    id: 'river', label: '18 BB river', description: 'Three spades on board',
    street: 'river', menu: 'original',
    draft: () => ({
      ...compactExample(), board: parseBoard('Qs Jd 7s 4c 2s'),
      pot: '24', oopStack: '18', ipStack: '18',
      oopRange: 'AsTs,QhQc:0.7,JcJh:0.5,AcTd:0.4',
      ipRange: 'KsJs,QdTh:0.7,7h7d:0.65,AhKh:0.45',
      oopBet: '25%,50%', ipBet: '25%,50%', maxRaises: '1',
    }),
  },
  {
    id: 'deep-flop', label: '100 BB flop', description: 'Connected two-tone board',
    street: 'flop', menu: 'original',
    draft: () => ({
      ...compactExample(), board: parseBoard('Jh 8h 5c'),
      pot: '10', oopStack: '100', ipStack: '100',
      oopRange: 'QhTh,JdJs:0.55,9s8s:0.7,AsAc:0.35',
      ipRange: 'AhKh,QdJc:0.6,JcTc:0.4,7c6c:0.65',
    }),
  },
] as const satisfies readonly LivePracticeExample[];
