'use client';

import {
  HOME_GAME_IDENTITY,
  HOME_RULES_SHA256,
  identityForHand,
} from '@/lib/practice-game-identity';

import Link from 'next/link';
import { PageHeading } from '@/components/design/DesignShell';
import { PracticeToolbar } from '@/components/practice/PracticeToolbar';
import { useCallback, useEffect, useRef, useState } from 'react';
import { BarChart3, Info, Settings2, X } from 'lucide-react';
import { AnalystRail, type RailTab } from '@/components/practice/AnalystRail';
import { PracticeTable } from '@/components/practice/PracticeTable';
import {
  applyAction,
  canonicalPolicyHash,
  createHand,
  handBucket,
  isPreflopRoundComplete,
  otherSeat,
  stopForReview,
} from '@/lib/practice-engine';
import {
  gradePolicyChoice,
  hasClearPracticeDecision,
  playableActionChoices,
  practiceActionChoices,
  samplePolicyAction,
  validatePolicyNode,
} from '@/lib/practice-grading';
import {
  loadPracticeSettings,
  nextHeroSeat,
  postflopStreetForHand,
  savePracticeSettings,
  structuralSettingsChanged,
} from '@/lib/practice';
import {
  loadPracticeHands,
  savePracticeHand,
  subscribePracticeHistory,
} from '@/lib/practice-history';
import { PracticeContinuationCache } from '@/lib/practice-continuation';
import {
  adaptationConfigForRuntime,
  buildOpponentModel,
} from '@/lib/opponent-model';
import {
  getStoredPracticeManifests,
  PUSH_FOLD_MANIFEST,
} from '@/lib/practice-models';
import {
  PolicyUnavailableError,
  PracticePolicyClient,
  type PinnedPracticeModel,
} from '@/lib/practice-policy-client';
import {
  createPushFoldSpot,
  finishPushFoldHand,
  type PushFoldSpot,
} from '@/lib/push-fold-policy';
import {
  DEFAULT_PRACTICE_SETTINGS,
  isFullHandDepth,
  type HandState,
  type LegalAction,
  type OpponentModelSnapshot,
  type OpponentPolicyTrace,
  type PolicyManifest,
  type PolicyNode,
  type PracticeDecisionRecord,
  type PracticeHandRecord,
  type PracticeSettings,
  type PracticeStreet,
} from '@/lib/practice-types';

type TableStatus =
  | 'loading'
  | 'transitioning'
  | 'solving'
  | 'unavailable'
  | 'decision'
  | 'feedback'
  | 'review'
  | 'error';

function unavailableCopy(settings: PracticeSettings): string {
  if (settings.mode === 'postflop') {
    return `No accepted ${settings.depthBb}bb full-hand policy is available to replay a reachable postflop line. The table will not fabricate or score a fallback strategy.`;
  }
  if (settings.mode === 'preflop') {
    return 'No accepted full no-limit model is installed for a complete preflop round. Push/fold remains available as its validated subtype.';
  }
  return `The ${settings.depthBb}bb full-hand seeds have not passed every activation gate. The depth remains hidden and the table will not substitute a strategy.`;
}

const STREET_INDEX: Record<PracticeStreet, number> = {
  preflop: 0,
  flop: 1,
  turn: 2,
  river: 3,
};

function postflopReplayPause(): Promise<void> {
  if (
    typeof window === 'undefined' ||
    window.matchMedia('(prefers-reduced-motion: reduce)').matches
  ) {
    return Promise.resolve();
  }
  return new Promise((resolve) => window.setTimeout(resolve, 180));
}

function fullHandDepths(manifests: PolicyManifest[]): number[] {
  return [
    ...new Set(
      manifests
        .filter(
          (manifest) =>
            manifest.subtype === 'full-hand' &&
            manifest.active &&
            manifest.validation.status === 'accepted'
        )
        .flatMap((manifest) => manifest.depthsBb)
        .filter(isFullHandDepth)
    ),
  ].sort((first, second) => first - second);
}

function stopAfterPreflop(state: HandState): HandState {
  return stopForReview(
    { ...state, street: 'preflop', board: [] },
    'preflop-complete'
  );
}

async function checkedPolicyNode(
  client: PracticePolicyClient,
  pinned: PinnedPracticeModel,
  state: HandState,
  profile: OpponentModelSnapshot,
  usage: 'grading' | 'opponent'
): Promise<{ node: PolicyNode; trace: OpponentPolicyTrace | null }> {
  const result = await client.lookupState({ pinned, state, profile, usage });
  const { node } = result;
  const expectedHash = await canonicalPolicyHash(state);
  const errors = validatePolicyNode(node);
  if (node.stateHash !== expectedHash) errors.push('Policy node hash mismatch');
  for (const action of node.actions) {
    try {
      applyAction(state, action);
    } catch (error) {
      errors.push(
        `${action.id} is illegal: ${error instanceof Error ? error.message : 'unknown error'}`
      );
    }
  }
  if (errors.length > 0) {
    throw new PolicyUnavailableError(
      `The pinned policy node failed validation: ${errors.join('; ')}`
    );
  }
  return result;
}

async function advancePolicyToHero(input: {
  client: PracticePolicyClient;
  pinned: PinnedPracticeModel;
  state: HandState;
  mode: PracticeSettings['mode'];
  profile: OpponentModelSnapshot;
  onProgress: (state: HandState) => void;
  onOpponentPolicy: (trace: OpponentPolicyTrace) => void;
}): Promise<{ state: HandState; node: PolicyNode | null }> {
  let state = input.state;
  for (let actionCount = 0; actionCount < 64; actionCount++) {
    if (state.terminal) return { state, node: null };
    const heroTurn = state.toAct === state.hero;
    const lookup = await checkedPolicyNode(
      input.client,
      input.pinned,
      state,
      input.profile,
      heroTurn ? 'grading' : 'opponent'
    );
    if (lookup.trace) input.onOpponentPolicy(lookup.trace);
    if (heroTurn) {
      if (
        input.mode === 'full-hand' ||
        state.street !== 'preflop' ||
        hasClearPracticeDecision(lookup.node.actions)
      ) {
        return { state, node: lookup.node };
      }
    }
    const previous = state;
    state = applyAction(state, samplePolicyAction(lookup.node.actions));
    input.onProgress(state);
    if (input.mode === 'preflop' && isPreflopRoundComplete(previous, state)) {
      state = stopAfterPreflop(state);
      input.onProgress(state);
      return { state, node: null };
    }
  }
  throw new PolicyUnavailableError(
    'The sampled policy line exceeded the supported action history.'
  );
}

interface PreparedContinuation {
  state: HandState;
  node: PolicyNode | null;
  opponentPolicies: OpponentPolicyTrace[];
}

async function prepareFullHandContinuation(input: {
  client: PracticePolicyClient;
  pinned: PinnedPracticeModel;
  state: HandState;
  profile: OpponentModelSnapshot;
  onProgress: (state: HandState) => void;
}): Promise<PreparedContinuation> {
  const opponentPolicies: OpponentPolicyTrace[] = [];
  const advanced = await advancePolicyToHero({
    ...input,
    mode: 'full-hand',
    onOpponentPolicy: (trace) => opponentPolicies.push(trace),
  });
  return { ...advanced, opponentPolicies };
}

async function advancePolicyToPostflopDecision(input: {
  client: PracticePolicyClient;
  pinned: PinnedPracticeModel;
  state: HandState;
  targetStreet: Exclude<PracticeStreet, 'preflop'>;
  profile: OpponentModelSnapshot;
  onProgress: (state: HandState) => void;
  onOpponentPolicy: (trace: OpponentPolicyTrace) => void;
}): Promise<{ state: HandState; node: PolicyNode | null }> {
  let state = input.state;
  for (let actionCount = 0; actionCount < 64; actionCount++) {
    if (state.terminal) return { state, node: null };
    if (STREET_INDEX[state.street] > STREET_INDEX[input.targetStreet]) {
      return { state, node: null };
    }
    if (state.street === input.targetStreet && state.toAct === state.hero) {
      const lookup = await checkedPolicyNode(
        input.client,
        input.pinned,
        state,
        input.profile,
        'grading'
      );
      if (hasClearPracticeDecision(lookup.node.actions)) {
        return { state, node: lookup.node };
      }
      state = applyAction(state, samplePolicyAction(lookup.node.actions));
      input.onProgress(state);
      await postflopReplayPause();
      continue;
    }

    const lookup = await checkedPolicyNode(
      input.client,
      input.pinned,
      state,
      input.profile,
      state.toAct === state.hero ? 'grading' : 'opponent'
    );
    if (lookup.trace) input.onOpponentPolicy(lookup.trace);
    state = applyAction(state, samplePolicyAction(lookup.node.actions));
    input.onProgress(state);
    await postflopReplayPause();
  }
  throw new PolicyUnavailableError(
    'The sampled policy line exceeded the supported action history.'
  );
}

export default function PracticePage() {
  const [settings, setSettings] = useState<PracticeSettings>(
    DEFAULT_PRACTICE_SETTINGS
  );
  const [pendingSettings, setPendingSettings] =
    useState<PracticeSettings | null>(null);
  const [spot, setSpot] = useState<PushFoldSpot | null>(null);
  const [state, setState] = useState<HandState | null>(null);
  const [activeNode, setActiveNode] = useState<PolicyNode | null>(null);
  const [manifests, setManifests] = useState<PolicyManifest[]>(() =>
    getStoredPracticeManifests()
  );
  const [handManifest, setHandManifest] = useState<PolicyManifest | null>(null);
  const [currentHandDecisions, setCurrentHandDecisions] = useState<
    PracticeDecisionRecord[]
  >([]);
  const [status, setStatus] = useState<TableStatus>('loading');
  const [errorMessage, setErrorMessage] = useState('');
  const [selectedActionId, setSelectedActionId] = useState<string | null>(null);
  const [feedback, setFeedback] = useState<PracticeDecisionRecord | null>(null);
  const [recentHands, setRecentHands] = useState<PracticeHandRecord[]>([]);
  const [opponentModel, setOpponentModel] =
    useState<OpponentModelSnapshot | null>(null);
  const [sessionDecisions, setSessionDecisions] = useState<
    PracticeDecisionRecord[]
  >([]);
  const [completedHands, setCompletedHands] = useState(0);
  const [railTab, setRailTab] = useState<RailTab>('settings');
  const [historyWarning, setHistoryWarning] = useState('');
  const [goalSummary, setGoalSummary] = useState(false);
  const [mobileRailOpen, setMobileRailOpen] = useState(false);
  const decisionStartedAt = useRef(0);
  const handStartedAt = useRef(0);
  const requestId = useRef(0);
  const policyClientRef = useRef<PracticePolicyClient | null>(null);
  const pinnedModelRef = useRef<PinnedPracticeModel | null>(null);
  const recentHandsRef = useRef<PracticeHandRecord[]>([]);
  const opponentModelRef = useRef<OpponentModelSnapshot | null>(null);
  const opponentQueriesRef = useRef<OpponentPolicyTrace[]>([]);
  const continuationCacheRef = useRef(
    new PracticeContinuationCache<PreparedContinuation, HandState>()
  );
  const goalTargetRef = useRef<number | null>(null);
  const goalReachedRef = useRef(false);
  const mobileSheetRef = useRef<HTMLElement | null>(null);
  const mobileCloseRef = useRef<HTMLButtonElement | null>(null);
  if (!policyClientRef.current) {
    policyClientRef.current = new PracticePolicyClient(
      undefined,
      undefined,
      manifests
    );
  }

  const prepareContinuation = useCallback(
    (
      continuationState: HandState,
      pinned: PinnedPracticeModel,
      profile: OpponentModelSnapshot
    ) =>
      continuationCacheRef.current.prepare(continuationState, (onProgress) =>
        prepareFullHandContinuation({
          client: policyClientRef.current as PracticePolicyClient,
          pinned,
          state: continuationState,
          profile,
          onProgress,
        })
      ),
    []
  );

  const beginHand = useCallback(
    async (nextSettings: PracticeSettings, handNumber: number) => {
      const currentRequest = ++requestId.current;
      continuationCacheRef.current.clear();
      setSelectedActionId(null);
      setFeedback(null);
      setErrorMessage('');
      setGoalSummary(false);
      setActiveNode(null);
      setCurrentHandDecisions([]);
      setHandManifest(null);
      setOpponentModel(null);
      opponentModelRef.current = null;
      opponentQueriesRef.current = [];
      goalReachedRef.current = false;
      pinnedModelRef.current = null;

      setStatus('loading');
      try {
        if (
          nextSettings.gameProfileId &&
          nextSettings.gameProfileId !== HOME_GAME_IDENTITY.profileId
        ) {
          throw new PolicyUnavailableError(
            'No qualified rake-aware practice policy is installed for this profile. Select Home game to continue.'
          );
        }
        if (nextSettings.mode === 'push-fold') {
          const nextSpot = await createPushFoldSpot({
            depthBb: nextSettings.pushFoldDepthBb,
            hero: nextHeroSeat(nextSettings.heroSeat, handNumber),
            handNumber,
          });
          if (currentRequest !== requestId.current) return;
          pinnedModelRef.current = null;
          setHandManifest(PUSH_FOLD_MANIFEST);
          setSpot(nextSpot);
          setState(nextSpot.state);
          setActiveNode(nextSpot.node);
          setStatus('decision');
          handStartedAt.current = Date.now();
          decisionStartedAt.current = performance.now();
          return;
        }

        const client = policyClientRef.current as PracticePolicyClient;
        const pinned = await client.pinFullHandModel(
          nextSettings.depthBb,
          nextSettings.gameProfileId
        );
        if (currentRequest !== requestId.current) return;
        pinnedModelRef.current = pinned;
        const neuralRuntime =
          pinned.manifest.runtime?.kind === 'neural-deep-cfr-v1'
            ? pinned.manifest.runtime
            : undefined;
        const profile = buildOpponentModel(
          recentHandsRef.current,
          neuralRuntime ? nextSettings.opponentStyle : 'baseline',
          adaptationConfigForRuntime(neuralRuntime),
          { rulesSha256: HOME_RULES_SHA256, depthBb: nextSettings.depthBb }
        );
        opponentModelRef.current = profile;
        setOpponentModel(profile);
        setHandManifest(pinned.manifest);
        setSpot(null);
        handStartedAt.current = Date.now();

        // A BB drill is conditioned on the opponent taking an action that
        // actually reaches the hero. Terminal folds before the first hero
        // decision are authentic but not useful practice spots, so resample.
        for (let attempt = 0; attempt < 128; attempt++) {
          opponentQueriesRef.current = [];
          const initial = createHand({
            id: `full-${handNumber}-${attempt}-${pinned.manifest.version}`,
            modelVersion: pinned.manifest.version,
            depthBb: nextSettings.depthBb,
            button: 'button-small-blind',
            hero: nextHeroSeat(nextSettings.heroSeat, handNumber),
          });
          if (currentRequest !== requestId.current) return;
          const sharedCallbacks = {
            onProgress: () => undefined,
            onOpponentPolicy: (trace: OpponentPolicyTrace) => {
              if (currentRequest === requestId.current) {
                opponentQueriesRef.current.push(trace);
              }
            },
          };
          const advanced =
            nextSettings.mode === 'postflop'
              ? await advancePolicyToPostflopDecision({
                  client,
                  pinned,
                  state: initial,
                  targetStreet: postflopStreetForHand(
                    nextSettings.postflopStreets,
                    handNumber
                  ),
                  profile,
                  ...sharedCallbacks,
                })
              : await advancePolicyToHero({
                  client,
                  pinned,
                  state: initial,
                  mode: nextSettings.mode,
                  profile,
                  ...sharedCallbacks,
                });
          if (currentRequest !== requestId.current) return;
          if (advanced.state.terminal || !advanced.node) continue;
          setState(advanced.state);
          setActiveNode(advanced.node);
          if (nextSettings.mode === 'full-hand' && advanced.node) {
            const branches = playableActionChoices(advanced.node.actions).sort(
              (first, second) => second.probability - first.probability
            );
            for (const action of branches) {
              const branch = applyAction(advanced.state, action);
              if (branch.terminal) continue;
              const prepared = prepareContinuation(branch, pinned, profile);
              void prepared.promise.catch(() => undefined);
            }
          }
          setStatus('decision');
          decisionStartedAt.current = performance.now();
          return;
        }
        throw new PolicyUnavailableError(
          'No reachable hero decision was sampled from the pinned model.'
        );
      } catch (error) {
        if (currentRequest !== requestId.current) return;
        setStatus(
          pinnedModelRef.current || !(error instanceof PolicyUnavailableError)
            ? 'error'
            : 'unavailable'
        );
        setErrorMessage(
          error instanceof Error
            ? error.message
            : 'Could not load the practice spot.'
        );
      }
    },
    [prepareContinuation]
  );

  useEffect(() => {
    const initialize = async () => {
      const loaded = loadPracticeSettings();
      let availableManifests = getStoredPracticeManifests();
      try {
        availableManifests =
          (await policyClientRef.current?.loadManifests()) ??
          availableManifests;
      } catch {
        // Fall back gracefully to existing stored manifests
      }

      setManifests(availableManifests);
      const hands = await loadPracticeHands(500);
      recentHandsRef.current = hands;
      setRecentHands(hands.slice(0, 100));
      const availableDepths = fullHandDepths(availableManifests);
      const effective =
        loaded.mode !== 'push-fold' &&
        availableDepths.length > 0 &&
        !availableDepths.includes(loaded.depthBb)
          ? {
              ...loaded,
              depthBb: availableDepths[0] as PracticeSettings['depthBb'],
            }
          : loaded;
      setSettings(effective);
      if (effective !== loaded) savePracticeSettings(effective);
      goalTargetRef.current =
        effective.decisionGoal === 'continuous' ? null : effective.decisionGoal;
      void beginHand(effective, 0);
    };
    void initialize();
  }, [beginHand]);

  useEffect(() => {
    let active = true;
    const refresh = async () => {
      const hands = await loadPracticeHands(500);
      if (active) {
        recentHandsRef.current = hands;
        setRecentHands(hands.slice(0, 100));
      }
    };
    const unsubscribe = subscribePracticeHistory(() => void refresh());
    return () => {
      active = false;
      unsubscribe();
    };
  }, []);

  useEffect(() => {
    if (!mobileRailOpen) return;
    const previouslyFocused =
      document.activeElement instanceof HTMLElement
        ? document.activeElement
        : null;
    const close = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        setMobileRailOpen(false);
        return;
      }
      if (event.key !== 'Tab') return;
      const focusable = Array.from(
        mobileSheetRef.current?.querySelectorAll<HTMLElement>(
          'button:not(:disabled), select:not(:disabled), summary, a[href], [tabindex]:not([tabindex="-1"])'
        ) ?? []
      ).filter(
        (element) =>
          element.tabIndex >= 0 && element.getClientRects().length > 0
      );
      if (!focusable?.length) return;
      const first = focusable[0];
      const last = focusable[focusable.length - 1];
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    };
    window.addEventListener('keydown', close);
    mobileCloseRef.current?.focus({ preventScroll: true });
    return () => {
      window.removeEventListener('keydown', close);
      previouslyFocused?.focus({ preventScroll: true });
    };
  }, [mobileRailOpen]);

  function updateSettings(next: PracticeSettings) {
    savePracticeSettings(next);
    if (settings.decisionGoal !== next.decisionGoal) {
      goalTargetRef.current =
        next.decisionGoal === 'continuous'
          ? null
          : sessionDecisions.length + next.decisionGoal;
      goalReachedRef.current = false;
      setGoalSummary(false);
    }
    if (
      (status === 'decision' || status === 'feedback') &&
      state &&
      !state.terminal &&
      structuralSettingsChanged(settings, next)
    ) {
      setPendingSettings(next);
      return;
    }
    setSettings(next);
    setPendingSettings(null);
    if (structuralSettingsChanged(settings, next)) {
      void beginHand(next, completedHands);
    }
  }

  async function finishAndSave(
    finished: HandState,
    decisions: PracticeDecisionRecord[],
    decisionCount: number
  ) {
    if (!finished.result)
      throw new Error('Completed practice hand has no result');
    const completedAt = Date.now();
    const opponent = otherSeat(finished.hero);
    const handRecord: PracticeHandRecord = {
      id: finished.id,
      startedAt: handStartedAt.current || completedAt,
      completedAt,
      modelVersion: finished.modelVersion,
      gameIdentity: identityForHand(finished),
      cashLedger: finished.cash,
      mode: settings.mode,
      depthBb: finished.depthBb,
      button: finished.button,
      hero: finished.hero,
      heroCards: [...finished.holeCards[finished.hero]],
      opponentCards: [...finished.holeCards[opponent]],
      board: [...finished.board],
      actions: finished.actionHistory,
      decisions,
      opponentModel: opponentModelRef.current ?? undefined,
      opponentPolicyQueries: [...opponentQueriesRef.current],
      result: finished.result,
    };
    setState(finished);
    setActiveNode(null);
    setFeedback(decisions.at(-1) ?? null);
    const profileHistory = [
      handRecord,
      ...recentHandsRef.current.filter((hand) => hand.id !== handRecord.id),
    ].slice(0, 500);
    recentHandsRef.current = profileHistory;
    setRecentHands(profileHistory.slice(0, 100));
    setCompletedHands((current) => current + 1);
    setStatus('review');
    setRailTab('feedback');
    if (
      goalTargetRef.current !== null &&
      decisionCount >= goalTargetRef.current
    ) {
      goalReachedRef.current = true;
    }
    if (goalReachedRef.current) {
      setGoalSummary(true);
      setRailTab('stats');
    }
    const saved = await savePracticeHand(handRecord);
    if (!saved) {
      setHistoryWarning(
        'This hand remains in the current run but could not be saved to IndexedDB.'
      );
    }
  }

  async function chooseAction(action: LegalAction) {
    const node = spot?.node ?? activeNode;
    if (status !== 'decision' || !state || !node || selectedActionId) return;
    setSelectedActionId(action.id);
    const responseMs = Math.max(
      0,
      performance.now() - decisionStartedAt.current
    );
    try {
      const grade = gradePolicyChoice(node, action.id);
      const previous = state;
      let next =
        settings.mode === 'push-fold'
          ? finishPushFoldHand(state, action)
          : applyAction(state, action);
      if (
        settings.mode === 'preflop' &&
        isPreflopRoundComplete(previous, next) &&
        !next.terminal
      ) {
        next = stopAfterPreflop(next);
      }
      if (settings.mode === 'postflop' && !next.terminal) {
        next = stopForReview(next, 'review-complete');
      }
      const answeredAt = Date.now();
      const latestOpponentAction = [...state.actionHistory]
        .reverse()
        .find(
          (historyAction) =>
            historyAction.street === state.street &&
            historyAction.actor !== state.hero
        );
      const decision: PracticeDecisionRecord = {
        id: `${state.id}-${state.actionHistory.length}-${answeredAt}`,
        handId: state.id,
        answeredAt,
        responseMs,
        modelVersion: state.modelVersion,
        gameIdentity: identityForHand(state),
        mode: settings.mode,
        depthBb: state.depthBb,
        street: state.street,
        position: state.hero,
        handBucket: handBucket(state.holeCards[state.hero]),
        facingAction:
          settings.mode === 'push-fold'
            ? state.hero === 'button-small-blind'
              ? 'first in'
              : 'BTN / SB all-in'
            : (latestOpponentAction?.label ??
              (state.street === 'preflop' ? 'first in' : 'checked to')),
        stateHash: node.stateHash,
        board: [...next.board],
        heroCards: [...state.holeCards[state.hero]],
        chosenAction: action,
        offeredActionIds: playableActionChoices(node.actions).map(
          (offered) => offered.id
        ),
        policyActions: node.actions,
        ...grade,
        opponentModel: opponentModelRef.current ?? undefined,
      };
      const handDecisions = [...currentHandDecisions, decision];
      const decisionCount = sessionDecisions.length + 1;

      if (
        settings.mode === 'full-hand' &&
        !next.terminal &&
        pinnedModelRef.current &&
        opponentModelRef.current
      ) {
        const pinned = pinnedModelRef.current;
        const profile = opponentModelRef.current;
        const prepared = prepareContinuation(next, pinned, profile);
        // Preparation is speculative until Continue is clicked. The cache
        // evicts failures so the normal Retry path can request it again.
        void prepared.promise.catch(() => undefined);
      }

      setState(next);
      setFeedback(decision);
      setCurrentHandDecisions(handDecisions);
      setSessionDecisions((current) => [...current, decision]);
      setRailTab('feedback');
      if (
        goalTargetRef.current !== null &&
        decisionCount >= goalTargetRef.current
      ) {
        goalReachedRef.current = true;
      }
      if (next.terminal) {
        await finishAndSave(next, handDecisions, decisionCount);
      } else {
        setStatus('feedback');
      }
    } catch (error) {
      setSelectedActionId(null);
      setStatus('error');
      setErrorMessage(
        error instanceof Error
          ? error.message
          : 'The action could not be applied.'
      );
    }
  }

  async function resumeFullHand() {
    const pinned = pinnedModelRef.current;
    const profile = opponentModelRef.current;
    if (!state || !pinned || !profile || state.terminal) {
      void beginHand(settings, completedHands);
      return;
    }
    const currentRequest = ++requestId.current;
    const followsPreflopDecision =
      currentHandDecisions.at(-1)?.street === 'preflop';
    setStatus(
      settings.mode !== 'full-hand'
        ? 'loading'
        : followsPreflopDecision
          ? 'transitioning'
          : 'solving'
    );
    setSelectedActionId(null);
    setFeedback(null);
    setErrorMessage('');
    try {
      if (settings.mode === 'full-hand') {
        const continuation = prepareContinuation(state, pinned, profile);
        const unsubscribe = continuation.subscribe((progress) => {
          if (currentRequest === requestId.current) setState(progress);
        });
        let prepared: PreparedContinuation;
        try {
          prepared = await continuation.promise;
        } finally {
          unsubscribe();
        }
        if (currentRequest !== requestId.current) return;
        opponentQueriesRef.current.push(...prepared.opponentPolicies);
        setState(prepared.state);
        if (prepared.state.terminal) {
          await finishAndSave(
            prepared.state,
            currentHandDecisions,
            sessionDecisions.length
          );
          return;
        }
        setActiveNode(prepared.node);
        setStatus('decision');
        decisionStartedAt.current = performance.now();
        return;
      }

      const advanced = await advancePolicyToHero({
        client: policyClientRef.current as PracticePolicyClient,
        pinned,
        state,
        mode: settings.mode,
        profile,
        onProgress: (progress) => {
          if (currentRequest === requestId.current) setState(progress);
        },
        onOpponentPolicy: (trace) => {
          if (currentRequest === requestId.current) {
            opponentQueriesRef.current.push(trace);
          }
        },
      });
      if (currentRequest !== requestId.current) return;
      setState(advanced.state);
      if (advanced.state.terminal) {
        await finishAndSave(
          advanced.state,
          currentHandDecisions,
          sessionDecisions.length
        );
        return;
      }
      setActiveNode(advanced.node);
      setStatus('decision');
      decisionStartedAt.current = performance.now();
    } catch (error) {
      if (currentRequest !== requestId.current) return;
      setStatus('error');
      setErrorMessage(
        error instanceof Error
          ? error.message
          : 'The pinned continuation policy is unavailable.'
      );
    }
  }

  function continueHand() {
    if (status === 'feedback') {
      void resumeFullHand();
      return;
    }
    const next = pendingSettings ?? settings;
    if (goalSummary && next.decisionGoal !== 'continuous') {
      goalTargetRef.current =
        (goalTargetRef.current ?? sessionDecisions.length) + next.decisionGoal;
      goalReachedRef.current = false;
    }
    if (pendingSettings) {
      setSettings(pendingSettings);
      savePracticeSettings(pendingSettings);
      setPendingSettings(null);
    }
    void beginHand(next, completedHands);
  }

  function retry() {
    if (
      status === 'error' &&
      settings.mode !== 'postflop' &&
      state &&
      !state.terminal &&
      pinnedModelRef.current
    ) {
      void resumeFullHand();
      return;
    }
    void beginHand(settings, completedHands);
  }

  const retryRef = useRef(retry);
  retryRef.current = retry;

  useEffect(() => {
    const handleVisibility = () => {
      if (document.visibilityState === 'visible') {
        if (status === 'error' || status === 'unavailable') {
          retryRef.current();
        }
      }
    };
    document.addEventListener('visibilitychange', handleVisibility);
    return () => {
      document.removeEventListener('visibilitychange', handleVisibility);
    };
  }, [status]);

  const depths = fullHandDepths(manifests);
  const manifest = handManifest;
  const visibleFeedback =
    status === 'feedback' || status === 'review' ? feedback : null;

  return (
    <div className="practice-study pb-8 [&_.study-page-actions]:flex-wrap">
      <PageHeading title="Practice" meta="Heads-up · exact cards · no rake">
        <Link href="/practice/live" className="study-button-primary">Live solver</Link>
        <Link href="/practice/spots" className="study-button-secondary">Solved spots</Link>
        <Link href="/stats" className="study-button-secondary">
          <BarChart3 className="h-4 w-4" aria-hidden="true" />
          Stats
        </Link>
      </PageHeading>
      <PracticeToolbar
        settings={settings}
        pendingSettings={pendingSettings}
        onChange={updateSettings}
        fullDepths={depths}
      />

      {goalSummary && (
        <div
          className="mb-4 flex flex-wrap items-center justify-between gap-3 rounded-md border border-accent/35 bg-accent/10 px-4 py-3"
          role="status"
        >
          <div className="flex items-start gap-2">
            <Info className="mt-0.5 h-4 w-4 text-accent" aria-hidden="true" />
            <div>
              <p className="text-sm font-semibold">Decision goal reached</p>
              <p className="mt-0.5 text-xs text-muted">
                Hand complete. Continue when ready.
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={() => setRailTab('stats')}
            className="min-h-11 rounded-md border border-accent px-3 text-sm font-semibold focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
          >
            Run summary
          </button>
        </div>
      )}

      {pendingSettings && (
        <button
          type="button"
          onClick={() => setRailTab('settings')}
          className="mb-4 flex min-h-11 w-full items-center justify-between gap-3 rounded-md border border-accent/35 bg-accent/10 px-4 text-left text-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
        >
          <span>Settings change after this hand.</span>
          <Settings2 className="h-4 w-4 shrink-0" aria-hidden="true" />
        </button>
      )}

      <div className="practice-layout min-w-0">
        <PracticeTable
          state={state}
          node={spot?.node ?? activeNode}
          status={status}
          mode={settings.mode}
          unavailableMessage={unavailableCopy(settings)}
          errorMessage={errorMessage}
          revealOpponent={status === 'review'}
          selectedActionId={selectedActionId}
          onAction={(action) => void chooseAction(action)}
          onContinue={continueHand}
          onRetry={retry}
          onOpenAnalyst={() => setMobileRailOpen(true)}
        />
        <div className="practice-desktop-analyst hidden xl:block">
          <AnalystRail
            idPrefix="desktop-rail"
            tab={railTab}
            onTabChange={setRailTab}
            feedback={visibleFeedback}
            recentHands={recentHands}
            settings={settings}
            pendingSettings={pendingSettings}
            onSettingsChange={updateSettings}
            fullDepths={depths}
            manifest={manifest}
            sessionDecisions={sessionDecisions}
            historyWarning={historyWarning}
            opponentModel={opponentModel}
          />
        </div>
      </div>

      {mobileRailOpen && (
        <div
          className="fixed inset-0 z-50 bg-black/45 xl:hidden"
          role="presentation"
          onMouseDown={(event) => {
            if (event.target === event.currentTarget) setMobileRailOpen(false);
          }}
        >
          <section
            ref={mobileSheetRef}
            role="dialog"
            aria-modal="true"
            aria-label="Table analyst"
            className="absolute inset-x-0 bottom-0 max-h-[calc(100dvh-4rem)] overflow-hidden rounded-t-xl bg-bg pb-[env(safe-area-inset-bottom)] shadow-2xl"
          >
            <div className="flex min-h-12 items-center justify-between border-b border-border px-4">
              <p className="text-sm font-semibold">Table analyst</p>
              <button
                ref={mobileCloseRef}
                type="button"
                aria-label="Close analyst"
                onClick={() => setMobileRailOpen(false)}
                className="grid h-11 w-11 place-items-center rounded-md text-muted focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
              >
                <X className="h-5 w-5" aria-hidden="true" />
              </button>
            </div>
            <AnalystRail
              idPrefix="mobile-rail"
              tab={railTab}
              onTabChange={setRailTab}
              feedback={visibleFeedback}
              recentHands={recentHands}
              settings={settings}
              pendingSettings={pendingSettings}
              onSettingsChange={updateSettings}
              fullDepths={depths}
              manifest={manifest}
              sessionDecisions={sessionDecisions}
              historyWarning={historyWarning}
              opponentModel={opponentModel}
            />
          </section>
        </div>
      )}
    </div>
  );
}
