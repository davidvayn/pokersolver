import { buildDeepSetup, type DeepSetupInput } from './deep-setup';
import type { DeepSetupReply } from './deep-client';

// Keep combo expansion, board classification and dependent sampling off the UI thread.
self.onmessage = ({ data }: MessageEvent<DeepSetupInput>) => {
  let reply: DeepSetupReply;
  try {
    reply = { ok: true, result: buildDeepSetup(data) };
  } catch (error) {
    reply = { ok: false, message: error instanceof Error ? error.message : 'Unable to prepare these ranges' };
  }
  self.postMessage(reply);
};
