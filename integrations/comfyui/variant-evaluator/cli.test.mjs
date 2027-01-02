import fs from "node:fs";
import os from "node:os";
import {join} from "node:path";
import {spawnSync} from "node:child_process";
import assert from "node:assert/strict";
import {fixture,pending} from "./fixtures/synthetic.mjs";
const root=fs.mkdtempSync(join(os.tmpdir(),"ix-variant-synthetic-"));let n=0;
function call(f,name){const dir=join(root,name);fs.mkdirSync(dir);const args=[];for(const [k,v] of Object.entries(f)){if(!v)continue;const p=join(dir,k+".json");fs.writeFileSync(p,new Uint8Array(v.bytes));args.push("--"+k,p,"--"+k+"-sha",v.expected_sha256)}const x=spawnSync(process.execPath,["src/cli.ts",...args],{encoding:"utf8"});return {status:x.status,result:JSON.parse(x.stdout)}}
try{
 const a=call(fixture,"complete");assert.equal(a.status,0);assert.equal(a.result.verdict,"SYNTHETIC_REVIEW_CANDIDATE");n++;
 const b=call(pending,"pending");assert.equal(b.status,0);assert.equal(b.result.verdict,"HOLD");n++;
 const c=call({...fixture,quality:{...fixture.quality,expected_sha256:"f".repeat(64)}},"corrupt");assert.equal(c.status,2);assert.equal(c.result.verdict,"REJECTED");n++;
 const d=spawnSync(process.execPath,["src/cli.ts","--tool","forbidden"],{encoding:"utf8"});assert.equal(d.status,2);assert.equal(JSON.parse(d.stdout).verdict,"REJECTED");n++;
}finally{fs.rmSync(root,{recursive:true,force:true})}
console.log(n+" actual CLI synthetic entrypoint controls PASS.");
