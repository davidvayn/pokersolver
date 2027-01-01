import { buildDeepSetup, type DeepSetupInput } from './deep-setup';
import type { DeepSetupReply } from './deep-client';

// Expand and validate the imported weighted ranges off the UI thread.
self.onmessage = ({ data }: MessageEvent<DeepSetupInput>) => {
  let reply: DeepSetupReply;
  try {
    reply = { ok: true, result: buildDeepSetup(data) };
  } catch (error) {
    reply = { ok: false, message: error instanceof Error ? error.message : 'Unable to prepare these ranges' };
  }
  self.postMessage(reply);
};
