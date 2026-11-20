import {chromium} from '../../.cache/github-merged-20261031/code/frontend/node_modules/playwright/index.mjs';
import {resolve, dirname} from 'node:path';
import {fileURLToPath} from 'node:url';
import {mkdirSync, writeFileSync} from 'node:fs';
import assert from 'node:assert/strict';
const root = resolve(dirname(fileURLToPath(import.meta.url)), '../..');
const out = resolve(root, 'project_records/academic_report/figures');
mkdirSync(out, {recursive:true});
const browser = await chromium.launch({headless:true});
const evidence = {captured_at:new Date().toISOString(), source_commit:'f22ee4034626fb37be2dd97caee6da7934073a16', scope:'report_illustration_not_new_quality_evaluation', steps:[]};
try {
  const page = await browser.newPage({viewport:{width:1280,height:900},deviceScaleFactor:3});
  for (const [name,prompt,file] of [
    ['web_apple','A red apple on a white plate.','data/external20/images/images/01.png'],
    ['web_mismatch','A red bicycle parked in front of a white house.','data/external20/images/images/20.png'],
    ['web_count','Exactly three oranges on a blue ceramic plate. No other fruit. Overhead photograph.','data/image_eval_dataset_v2_20_anh/images/05.png']
  ]) {
    await page.goto('http://127.0.0.1:5173');
    await page.getByLabel('Prompt dùng để đối chiếu').fill(prompt);
    await page.getByLabel('Chọn ảnh').setInputFiles(resolve(root,file));
    const response = page.waitForResponse(r=>r.url().endsWith('/api/chat') && r.status()===200,{timeout:120000});
    await page.getByRole('button',{name:'Chấm ảnh',exact:true}).click();
    const body = await (await response).json();
    assert.match(body.model_version,/mlp-b8dba09efa0e-gate_sqrt-bed8ad38cb2d/);
    await page.locator('.result').waitFor();
    await page.screenshot({path:resolve(out,name+'_full.png'),fullPage:true});
    evidence.steps.push({name,prompt,image:file,response:body,capture:'full page; no cropping'});
  }
  evidence.status='PASS';
} catch(error) {
  evidence.status='FAIL'; evidence.error=String(error); throw error;
} finally {
  writeFileSync(resolve(out,'capture_evidence.json'),JSON.stringify(evidence,null,2));
  await browser.close();
}
console.log('Report screenshots: '+evidence.status);
