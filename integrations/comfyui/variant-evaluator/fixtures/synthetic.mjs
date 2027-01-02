// Every value below is synthetic, independent of any user run or machine.
import fs from "node:fs";
import {createHash} from "node:crypto";
import {canonicalHash} from "../src/evaluator.ts";
const sha=x=>createHash("sha256").update(x).digest("hex");
const blob=x=>{const b=Buffer.from(JSON.stringify(x,null,2)+"\n");return{bytes:b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength),expected_sha256:sha(b)}};
const flags={effect:"none",execution_authorized:false,apply_authorized:false,promotion:"HOLD"};
const wf=steps=>({source:{class_type:"ExampleSource",inputs:{seed:7}},sampler:{class_type:"ExampleSampler",inputs:{samples:["source",0],steps}}});
const p={schema:"ix.variant.policy.v1",mode:"compare-only",origin:"comfy-api",allowed_patch:{path:"sampler.inputs.steps",from:2,to:8},budgets:{wall_ms:1000,peak_memory_bytes:100000,read_bytes:100000},quality_minimum_delta:0,...flags};
const a=blob(wf(2)),b=blob(wf(8));
const proposal={schema:"ix.variant.proposal.v1",proposal_id:"synthetic-step-change",baseline_workflow_sha256:a.expected_sha256,patch:[p.allowed_patch],budgets:p.budgets,quality_minimum_delta:0,...flags};
const port=(name,type)=>({name,type,status:"verified"}),measurement={status:"unmeasured",duration_ms:null,source:null};
function ir(w){const x={schema:"ix.graph.ir.v1",origin:"comfy-api",source_sha256:w.expected_sha256,catalog_sha256:sha("synthetic catalog"),import_witness_sha256:sha("synthetic import"),ix_source:"a".repeat(40),nodes:[{id:"source",kind:"ExampleSource",backend:"comfy",effect:"unknown",effect_basis:"synthetic fixture",inputs:[port("seed","INT")],outputs:[port("0","DATA")],measurement},{id:"sampler",kind:"ExampleSampler",backend:"comfy",effect:"unknown",effect_basis:"synthetic fixture",inputs:[port("samples","DATA"),port("steps","INT")],outputs:[port("0","DATA")],measurement}],edges:[{from_node:"source",from_port:"0",to_node:"sampler",to_port:"samples",kind:"data",source_type:"DATA",target_type:"DATA",validation:"verified"}],topological_order:["source","sampler"],levels:[["source"],["sampler"]],provenance:{status:"verified"},execution_authorized:false};return blob({...x,canonical_sha256:canonicalHash(x)})}
const ai=ir(a),bi=ir(b);
const makeReceipt=(w,g,tag,status)=>({schema:"ix.variant.receipt.v1",mode:"synthetic",status,workflow_sha256:w.expected_sha256,ir_sha256:g.expected_sha256,environment_sha256:sha("synthetic environment"),case_sha256:sha("synthetic case"),artifact_sha256:status==="completed"?sha(tag):null,metrics:status==="completed"?{wall_ms:tag==="a"?100:500,peak_memory_bytes:5000,read_bytes:10000}:null,execution_authorized:false,promotion:"HOLD"});
const ar=makeReceipt(a,ai,"a","completed"),br=makeReceipt(b,bi,"b","completed");
const quality={schema:"ix.variant.quality.v1",mode:"synthetic",method:"synthetic score",scope:"same-case",reviewer:"synthetic fixture",proof_sha256:sha("synthetic quality proof"),baseline_artifact_sha256:ar.artifact_sha256,candidate_artifact_sha256:br.artifact_sha256,case_sha256:ar.case_sha256,baseline_score:0.4,candidate_score:0.7,higher_is_better:true};
export const fixture={policy:blob(p),proposal:blob(proposal),baselineWorkflow:a,candidateWorkflow:b,baselineIR:ai,candidateIR:bi,baselineReceipt:blob(ar),candidateReceipt:blob(br),quality:blob(quality)};
export const pending={...fixture,candidateReceipt:blob(makeReceipt(b,bi,"b","pending")),quality:undefined};
if(process.argv[2]){
 const directory=process.argv[2];fs.mkdirSync(directory,{recursive:false});
 const hashes={};for(const [key,input] of Object.entries(fixture)){const path=directory+"/"+key+".json";fs.writeFileSync(path,new Uint8Array(input.bytes),{flag:"wx"});hashes[key]=input.expected_sha256}fs.writeFileSync(directory+"/hashes.json",JSON.stringify(hashes,null,2)+"\n",{flag:"wx"});
}
