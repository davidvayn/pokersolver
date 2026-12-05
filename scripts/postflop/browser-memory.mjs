// Read-only, low-frequency sampling of the task-owned Chrome process tree.
// RSS sums double-count shared pages and do not capture between-sample peaks.
import {execFileSync} from 'node:child_process';
import {writeFileSync} from 'node:fs';
const [rootArg,output,countArg='60']=process.argv.slice(2),root=Number(rootArg),count=Number(countArg);
if(!output || !Number.isSafeInteger(root) || root<=1 || !Number.isSafeInteger(count) || count<1 || count>3600) throw new Error('Usage: node browser-memory.mjs ROOT_PID OUTPUT_JSON [SAMPLES<=3600]');
const samples=[];
for(let at=0;at<count;at++) {
  const rows=execFileSync('ps',['-A','-o','pid=,ppid=,rss='],{encoding:'utf8'}).trim().split('\n').map(line=>line.trim().split(/\s+/).map(Number));
  if(!rows.some(([pid])=>pid===root)) break;
  const selected=new Set([root]);let changed=true;
  while(changed) {changed=false;for(const [pid,parent] of rows) if(selected.has(parent)&&!selected.has(pid)){selected.add(pid);changed=true;}}
  samples.push({elapsedSample:at,processes:selected.size,rssBytes:rows.filter(([pid])=>selected.has(pid)).reduce((sum,row)=>sum+row[2]*1024,0)});
  if(at+1<count) await new Promise(resolve=>setTimeout(resolve,1000));
}
const report={schema:'postflop-browser-rss-samples-v1',root,intervalMs:1000,note:'Root and descendant process RSS; shared pages counted repeatedly; orphan crashpad excluded; sampled high-water, not guaranteed peak or physical footprint',sampledMaximumBytes:Math.max(0,...samples.map(s=>s.rssBytes)),samples};
writeFileSync(output,JSON.stringify(report,null,2)+'\n');console.log(JSON.stringify({samples:samples.length,sampledMaximumBytes:report.sampledMaximumBytes}));
