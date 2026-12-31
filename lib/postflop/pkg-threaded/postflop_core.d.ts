/* tslint:disable */
/* eslint-disable */

export class RiverSession {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Borrow both policies in the same WASM instance. Never materialize a
     * full tree in JavaScript or change the strategy pinned for navigation.
     */
    audit_expanded(expanded: RiverSession): string;
    /**
     * Additional workspace for a comparison of two live, qualified studies.
     */
    audit_scratch_bytes(): number;
    check(): string;
    /**
     * The worker needs quality on every check, but an identity only when
     * it can serve the policy. The public check() still hashes every result.
     */
    checkpoint(): string;
    finish_training(): void;
    freeze_for_expansion(): void;
    game_key(): string;
    has_warm_regrets(): boolean;
    constructor(json: string);
    release_warm_regrets(): void;
    step(count: number): void;
    view(strategy_key: string, path_json: string): string;
    warm_start_from(source: RiverSession, strength: number): void;
}

export function initThreadPool(num_threads: number): Promise<any>;

export function postflop_allocation_stats(): string;

export function postflop_request(json: string): string;

export function postflop_reset_allocation_peak(): void;

/**
 * Solving-layout preflight, including bounded compute lanes, without creating
 * policies, launching workers or conflating this with M1's proposed layout.
 */
export function postflop_solver_plan(json: string, workers: number): string;

export class wbg_rayon_PoolBuilder {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    build(): void;
    numThreads(): number;
    receiver(): number;
}

export function wbg_rayon_start_worker(receiver: number): void;

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly __wbg_riversession_free: (a: number, b: number) => void;
    readonly __wbg_wbg_rayon_poolbuilder_free: (a: number, b: number) => void;
    readonly initThreadPool: (a: number) => any;
    readonly postflop_allocation_stats: () => [number, number];
    readonly postflop_request: (a: number, b: number) => [number, number];
    readonly postflop_reset_allocation_peak: () => void;
    readonly postflop_solver_plan: (a: number, b: number, c: number) => [number, number];
    readonly riversession_audit_expanded: (a: number, b: number) => [number, number, number, number];
    readonly riversession_audit_scratch_bytes: (a: number) => number;
    readonly riversession_check: (a: number) => [number, number, number, number];
    readonly riversession_checkpoint: (a: number) => [number, number, number, number];
    readonly riversession_finish_training: (a: number) => [number, number];
    readonly riversession_freeze_for_expansion: (a: number) => [number, number];
    readonly riversession_game_key: (a: number) => [number, number];
    readonly riversession_has_warm_regrets: (a: number) => number;
    readonly riversession_new: (a: number, b: number) => [number, number, number];
    readonly riversession_release_warm_regrets: (a: number) => void;
    readonly riversession_step: (a: number, b: number) => [number, number];
    readonly riversession_view: (a: number, b: number, c: number, d: number, e: number) => [number, number, number, number];
    readonly riversession_warm_start_from: (a: number, b: number, c: number) => [number, number];
    readonly wbg_rayon_poolbuilder_build: (a: number) => void;
    readonly wbg_rayon_poolbuilder_numThreads: (a: number) => number;
    readonly wbg_rayon_poolbuilder_receiver: (a: number) => number;
    readonly wbg_rayon_start_worker: (a: number) => void;
    readonly memory: WebAssembly.Memory;
    readonly __externref_table_alloc: () => number;
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __wbindgen_free: (a: number, b: number, c: number) => void;
    readonly __wbindgen_malloc: (a: number, b: number) => number;
    readonly __wbindgen_realloc: (a: number, b: number, c: number, d: number) => number;
    readonly __externref_table_dealloc: (a: number) => void;
    readonly __wbindgen_thread_destroy: (a?: number, b?: number, c?: number) => void;
    readonly __wbindgen_start: (a: number) => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput, memory?: WebAssembly.Memory, thread_stack_size?: number }} module - Passing `SyncInitInput` directly is deprecated.
 * @param {WebAssembly.Memory} memory - Deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput, memory?: WebAssembly.Memory, thread_stack_size?: number } | SyncInitInput, memory?: WebAssembly.Memory): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput>, memory?: WebAssembly.Memory, thread_stack_size?: number }} module_or_path - Passing `InitInput` directly is deprecated.
 * @param {WebAssembly.Memory} memory - Deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput>, memory?: WebAssembly.Memory, thread_stack_size?: number } | InitInput | Promise<InitInput>, memory?: WebAssembly.Memory): Promise<InitOutput>;
