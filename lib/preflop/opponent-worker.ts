import { summarizeOpponentLog } from './opponent-import';

// The File stays local. Only public action counts cross back into the editor.
self.onmessage = async ({ data }: MessageEvent<File>) => {
  try {
    if (data.size > 8 * 1024 ** 2) throw new Error('Choose a JSON file up to 8 MiB.');
    self.postMessage({ rows: summarizeOpponentLog(await data.text()) });
  } catch (error) {
    self.postMessage({ error: error instanceof Error ? error.message : 'Could not read these hands.' });
  }
};
