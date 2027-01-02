// Experimental compare-only evaluator. No external effect, execution or promotion.
import {createHash} from "node:crypto";
type Obj=Record<string,any>;
export type Input={bytes:ArrayBuffer,expected_sha256:string};
export type Inputs={policy:Input,proposal:Input,baselineWorkflow:Input,candidateWorkflow:Input,baselineIR:Input,candidateIR:Input,baselineReceipt:Input,candidateReceipt?:Input,quality?:Input};
const LIMIT=2*1024*1024, HASH=/^[a-f0-9]{64}$/;
export function requireThat(ok:unknown,tag:string):asserts ok{if(!ok)throw Error(tag)}
function obj(x:unknown):Obj{requireThat(x!==null&&typeof x==="object"&&!Array.isArray(x)&&Object.getPrototypeOf(x)===Object.prototype,"OBJECT");return x as Obj}
function keys(x:Obj,allowed:string[]){requireThat(Object.keys(x).length===allowed.length&&allowed.every(k=>Object.hasOwn(x,k)),"FIELDS")}
function hash(x:unknown):string{requireThat(typeof x==="string"&&HASH.test(x)&&!/^0+$/.test(x),"HASH");return x}
function str(x:unknown,max=256):string{requireThat(typeof x==="string"&&x.length>0&&x.length<=max&&!/[\x00-\x1f\x7f]/.test(x),"STRING");return x}
function num(x:unknown,min=0,max=Number.MAX_SAFE_INTEGER):number{requireThat(typeof x==="number"&&Number.isFinite(x)&&x>=min&&x<=max,"NUMBER");return x}
function int(x:unknown,min=0,max=Number.MAX_SAFE_INTEGER):number{const n=num(x,min,max);requireThat(Number.isSafeInteger(n),"INTEGER");return n}
function array(x:unknown,max=256):any[]{requireThat(Array.isArray(x)&&x.length<=max,"ARRAY");return x}
export function canonical(v:any):string{if(Array.isArray(v))return "["+v.map(canonical).join(",")+"]";if(v&&typeof v==="object")return "{"+Object.keys(v).sort().map(k=>JSON.stringify(k)+":"+canonical(v[k])).join(",")+"}";return JSON.stringify(v)}
export const canonicalHash=(v:any)=>createHash("sha256").update(canonical(v),"utf8").digest("hex");
function exactNumberToken(token:string){
 requireThat(token.length<=128,"NUMERIC_TOKEN_SIZE");
 const n=Number(token);requireThat(Number.isFinite(n)&&!Object.is(n,-0),"NONFINITE_OR_NEGATIVE_ZERO");
 if(Number.isInteger(n))requireThat(Number.isSafeInteger(n),"UNSAFE_INTEGER");
 // Reject decimals that collapse onto a different numeric value during JS parsing.
 // Compare exact decimal significand/exponent before and after IEEE-754 parsing.
 function norm(v:string){const m=v.match(/^(-?)(\d+)(?:\.(\d+))?(?:[eE]([+-]?\d+))?$/);requireThat(m,"NUMBER_TOKEN");const exp=Number(m[4]??"0");requireThat(Number.isSafeInteger(exp)&&Math.abs(exp)<=1000,"NUMBER_EXPONENT");let digits=(m[2]+(m[3]??"")).replace(/^0+/,"");if(!digits)return "0";let shift=exp-(m[3]?.length??0);while(digits.endsWith("0")){digits=digits.slice(0,-1);shift++;}return m[1]+digits+"e"+shift}
 requireThat(norm(token)===norm(String(n)),"NUMBER_PRECISION_LOSS");
}
function noDuplicateKeys(text:string){
 let i=0;const ws=()=>{while(i<text.length&&/[\x20\t\r\n]/.test(text[i]))i++};function readString(){ws();const start=i;requireThat(text[i++]==='"',"JSON_STRING");while(i<text.length){const c=text[i++];if(c==="\\"){requireThat(i<text.length,"JSON_ESCAPE");i++;continue}if(c==='"')return JSON.parse(text.slice(start,i))}throw Error("JSON_STRING")}
 function val(depth:number):void{requireThat(depth<=64,"JSON_DEPTH");ws();const c=text[i];if(c==="{"){i++;ws();const seen=new Set<string>();if(text[i]==="}"){i++;return}while(true){const k=readString();requireThat(!seen.has(k),"DUPLICATE_KEY");seen.add(k);ws();requireThat(text[i++]===":","JSON_COLON");val(depth+1);ws();const ch=text[i++];if(ch==="}")return;requireThat(ch===",","JSON_COMMA")}}else if(c==="["){i++;ws();if(text[i]==="]"){i++;return}while(true){val(depth+1);ws();const ch=text[i++];if(ch==="]")return;requireThat(ch===",","JSON_COMMA")}}else if(c==='"'){readString()}else{const m=text.slice(i).match(/^(?:true|false|null|-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?)/);requireThat(m,"JSON_TOKEN");if(/^-?\d/.test(m[0]))exactNumberToken(m[0]);i+=m[0].length}}
 val(0);ws();requireThat(i===text.length,"JSON_TRAILING");
}
function decode(input:Input){requireThat(input.bytes instanceof ArrayBuffer&&input.bytes.byteLength>=2&&input.bytes.byteLength<=LIMIT,"INPUT_SIZE");const digest=createHash("sha256").update(new Uint8Array(input.bytes)).digest("hex");requireThat(digest===hash(input.expected_sha256),"DIGEST_MISMATCH");const text=new TextDecoder("utf-8",{fatal:true}).decode(input.bytes);noDuplicateKeys(text);return{value:obj(JSON.parse(text)),digest}}
function noEffect(v:Obj){requireThat(v.effect==="none"&&v.execution_authorized===false&&v.apply_authorized===false&&v.promotion==="HOLD","EFFECT_DENIED")}
const metrics=["wall_ms","peak_memory_bytes","read_bytes"];
function budgets(v:unknown,upper?:Obj){const p=obj(v);keys(p,metrics);for(const k of metrics)int(p[k],1,upper?.[k]??Number.MAX_SAFE_INTEGER);return p}
function validPatch(x:unknown){const p=obj(x);keys(p,["path","from","to"]);requireThat(/^[a-zA-Z0-9_-]{1,64}\.inputs\.steps$/.test(str(p.path)),"PATCH_PATH");int(p.from,1,1000);int(p.to,1,1000);requireThat(p.from!==p.to,"PATCH_NOOP");return p}
function contract(p:Obj,x:Obj){
 keys(p,["schema","mode","origin","allowed_patch","budgets","quality_minimum_delta","effect","execution_authorized","apply_authorized","promotion"]);noEffect(p);
 requireThat(p.schema==="ix.variant.policy.v1"&&p.mode==="compare-only"&&p.origin==="comfy-api","POLICY");const allowed=validPatch(p.allowed_patch),pb=budgets(p.budgets),min=num(p.quality_minimum_delta,0,1);
 keys(x,["schema","proposal_id","baseline_workflow_sha256","patch","budgets","quality_minimum_delta","effect","execution_authorized","apply_authorized","promotion"]);noEffect(x);
 requireThat(x.schema==="ix.variant.proposal.v1","PROPOSAL");str(x.proposal_id);hash(x.baseline_workflow_sha256);
 const patch=array(x.patch,1);requireThat(patch.length===1&&canonical(validPatch(patch[0]))===canonical(allowed),"PATCH_DENIED");
 return {patch:allowed,budgets:budgets(x.budgets,pb),minimum:num(x.quality_minimum_delta,min,1)}
}
function diff(a:any,b:any,path:string[]=[]):string[]{if(a===b)return[];if(Array.isArray(a)||Array.isArray(b))return canonical(a)===canonical(b)?[]:[path.join(".")];if(a&&b&&typeof a==="object"&&typeof b==="object"){const out:string[]=[];for(const k of [...new Set([...Object.keys(a),...Object.keys(b)])].sort()){const p=[...path,k];if(!Object.hasOwn(a,k)||!Object.hasOwn(b,k))out.push(p.join("."));else out.push(...diff(a[k],b[k],p))}return out}return[path.join(".")]}
function workflow(w:Obj){const ids=Object.keys(w);requireThat(ids.length>0&&ids.length<=256,"WORKFLOW_NODES");for(const id of ids){requireThat(/^[A-Za-z0-9_-]{1,64}$/.test(id),"NODE_ID");const n=obj(w[id]);keys(n,["class_type","inputs"]);str(n.class_type);const inputs=obj(n.inputs);requireThat(Object.keys(inputs).length<=128&&Object.keys(inputs).every(x=>/^[A-Za-z0-9_-]{1,128}$/.test(x)),"PORT_ID")}return w}
function compareWorkflows(a:Obj,b:Obj,patch:Obj){const [id,,field]=patch.path.split(".");requireThat(a[id]?.inputs?.[field]===patch.from&&b[id]?.inputs?.[field]===patch.to,"PATCH_VALUE");requireThat(canonical(diff(a,b))===canonical([patch.path]),"CHANGED_UNAPPROVED_FIELD")}
function ir(v:Obj,w:Obj,wsha:string){
 keys(v,["schema","origin","source_sha256","catalog_sha256","import_witness_sha256","ix_source","nodes","edges","topological_order","levels","provenance","execution_authorized","canonical_sha256"]);
 requireThat(v.schema==="ix.graph.ir.v1"&&v.origin==="comfy-api"&&v.execution_authorized===false&&v.source_sha256===wsha,"IR_SOURCE");hash(v.catalog_sha256);hash(v.import_witness_sha256);requireThat(/^[a-f0-9]{40}$/.test(str(v.ix_source)),"IR_VERSION");const raw={...v};delete raw.canonical_sha256;requireThat(canonicalHash(raw)===hash(v.canonical_sha256),"IR_CANONICAL");
 const nodes=array(v.nodes),by=new Map<string,Obj>();requireThat(nodes.length===Object.keys(w).length,"IR_NODES");
 for(const n of nodes.map(obj)){
  keys(n,["id","kind","backend","effect","effect_basis","inputs","outputs","measurement"]);requireThat(typeof n.id==="string"&&Object.hasOwn(w,n.id)&&!by.has(n.id)&&n.kind===w[n.id].class_type&&n.backend==="comfy","IR_NODE");requireThat(["unknown","external-declared"].includes(n.effect),"IR_EFFECT");str(n.effect_basis);by.set(n.id,n);
  const inputNames=new Set<string>();for(const p of array(n.inputs,128).map(obj)){keys(p,["name","type","status"]);const name=str(p.name);requireThat(Object.hasOwn(w[n.id].inputs,name)&&!inputNames.has(name),"IR_INPUT");inputNames.add(name);requireThat(["verified","unverified-target-port","unverified-polymorphic"].includes(p.status),"IR_PORT_STATUS");if(p.type!==null)str(p.type);if(p.status==="verified")requireThat(p.type!==null,"IR_PORT_TYPE")}
  requireThat(inputNames.size===Object.keys(w[n.id].inputs).length,"IR_PORTS");const outNames=new Set<string>();for(const p of array(n.outputs,128).map(obj)){keys(p,["name","type","status"]);requireThat(/^\d+$/.test(str(p.name))&&!outNames.has(p.name)&&p.status==="verified","IR_OUTPUT");outNames.add(p.name);str(p.type)}
  const m=obj(n.measurement);keys(m,["status","duration_ms","source"]);if(m.status==="unmeasured")requireThat(m.duration_ms===null&&m.source===null,"IR_INVENTED_COST");else{requireThat(m.status==="measured","IR_COST_STATUS");int(m.duration_ms);str(m.source)}
 }
 const edges=array(v.edges,2048).map(obj),incoming=new Map([...by.keys()].map(id=>[id,[] as string[]])),seen=new Set<string>();
 for(const e of edges){keys(e,["from_node","from_port","to_node","to_port","kind","source_type","target_type","validation"]);const from=by.get(e.from_node),to=by.get(e.to_node);requireThat(from&&to&&from!==to&&e.kind==="data","IR_EDGE");const fp=from.outputs.find((p:Obj)=>p.name===e.from_port),tp=to.inputs.find((p:Obj)=>p.name===e.to_port);requireThat(fp&&tp&&e.source_type===fp.type&&e.target_type===tp.type&&e.validation===tp.status,"IR_EDGE_TYPE");if(e.validation==="verified")requireThat(e.source_type===e.target_type,"IR_VERIFIED_TYPE_MISMATCH");const link=w[e.to_node].inputs[e.to_port];requireThat(Array.isArray(link)&&link.length===2&&link[0]===e.from_node&&String(link[1])===e.from_port,"IR_LINK");const key=e.to_node+"\0"+e.to_port;requireThat(!seen.has(key),"IR_DUPLICATE_EDGE");seen.add(key);incoming.get(e.to_node)!.push(e.from_node)}
 for(const [id,n] of by)for(const p of n.inputs){const x=w[id].inputs[p.name];if(Array.isArray(x)&&x.length===2&&typeof x[0]==="string"&&Object.hasOwn(w,x[0])&&Number.isInteger(x[1]))requireThat(seen.has(id+"\0"+p.name),"IR_MISSING_LINK")}
 const order=array(v.topological_order),levels=array(v.levels);requireThat(order.length===by.size&&new Set(order).size===by.size&&order.every(x=>by.has(x)),"IR_ORDER");const pos=new Map(order.map((id,i)=>[id,i])),level=new Map<string,number>();levels.forEach((r,i)=>{const row=array(r);requireThat(row.length>0,"IR_EMPTY_LEVEL");for(const id of row){requireThat(by.has(id)&&!level.has(id),"IR_LEVEL");level.set(id,i)}});requireThat(level.size===by.size,"IR_LEVEL_COUNT");for(const [id,parents] of incoming)requireThat(parents.every(p=>pos.get(p)!<pos.get(id)!)&&level.get(id)===Math.max(0,...parents.map(p=>level.get(p)!+1)),"IR_CYCLE_OR_ORDER");
 const provenance=obj(v.provenance);requireThat(["verified","partial"].includes(provenance.status),"IR_PROVENANCE");const fullyTyped=nodes.every((n:Obj)=>n.inputs.every((p:Obj)=>p.status==="verified"))&&edges.every(e=>e.validation==="verified");requireThat(provenance.status!=="verified"||fullyTyped,"IR_COVERAGE");
 return {fullyTyped,provenanceVerified:provenance.status==="verified",shape:{nodes:nodes.map((n:Obj)=>({id:n.id,kind:n.kind,inputs:n.inputs.map((p:Obj)=>p.name).sort(),outputs:n.outputs.map((p:Obj)=>({name:p.name,type:p.type})).sort((a:Obj,b:Obj)=>a.name.localeCompare(b.name))})).sort((a:Obj,b:Obj)=>a.id.localeCompare(b.id)),edges:edges.map(e=>({from_node:e.from_node,from_port:e.from_port,to_node:e.to_node,to_port:e.to_port,source_type:e.source_type})).map(canonical).sort()}}
}
function receipt(v:Obj,wsha:string,irsha:string){
 const required=["schema","mode","status","workflow_sha256","ir_sha256","environment_sha256","case_sha256","artifact_sha256","execution_authorized","promotion"];requireThat(required.every(k=>Object.hasOwn(v,k))&&Object.keys(v).every(k=>required.includes(k)||k==="metrics"),"FIELDS");
 requireThat(v.schema==="ix.variant.receipt.v1"&&["synthetic","caller-attested"].includes(v.mode)&&["completed","pending","failed"].includes(v.status)&&v.workflow_sha256===wsha&&v.ir_sha256===irsha&&v.execution_authorized===false&&v.promotion==="HOLD","RECEIPT_BINDING");hash(v.environment_sha256);hash(v.case_sha256);
 if(v.status==="completed"){hash(v.artifact_sha256);if(v.metrics!=null){const m=obj(v.metrics);requireThat(Object.keys(m).every(k=>metrics.includes(k)),"METRIC_FIELDS");for(const k of metrics)if(m[k]!=null)int(m[k])}}
 else requireThat(v.artifact_sha256===null&&v.metrics==null,"NONTERMINAL_METRICS");
 return v;
}
function quality(v:Obj,a:Obj,b:Obj,min:number){
 keys(v,["schema","mode","method","scope","reviewer","proof_sha256","baseline_artifact_sha256","candidate_artifact_sha256","case_sha256","baseline_score","candidate_score","higher_is_better"]);
 requireThat(v.schema==="ix.variant.quality.v1"&&v.mode===a.mode&&v.mode===b.mode&&v.scope==="same-case"&&v.higher_is_better===true&&v.baseline_artifact_sha256===a.artifact_sha256&&v.candidate_artifact_sha256===b.artifact_sha256&&v.case_sha256===a.case_sha256,"QUALITY_BINDING");str(v.method);str(v.reviewer);hash(v.proof_sha256);const delta=num(v.candidate_score,0,1)-num(v.baseline_score,0,1);return {delta,pass:delta>=min}
}
export async function evaluate(input:Inputs){
 const result:Obj={schema:"ix.variant.evaluation.v1",mode:"compare-only",verdict:"HOLD",execution_authorized:false,apply_authorized:false,promotion:"HOLD",automatic_actions:[],stages:[],reasons:[],proofs:{}};
 const stage=(id:string,status:string,extra?:Obj)=>result.stages.push({id,status,...(extra?{detail:extra}:{})});const hold=(reason:string)=>result.reasons.push(reason);
 try{
  const po=decode(input.policy),pr=decode(input.proposal),policy=contract(po.value,pr.value);result.proofs.policy_sha256=po.digest;result.proofs.proposal_sha256=pr.digest;stage("policy","PASS");
  const aw=decode(input.baselineWorkflow),bw=decode(input.candidateWorkflow);workflow(aw.value);workflow(bw.value);requireThat(pr.value.baseline_workflow_sha256===aw.digest,"BASELINE_BINDING");compareWorkflows(aw.value,bw.value,policy.patch);result.proofs.baseline_workflow_sha256=aw.digest;result.proofs.candidate_workflow_sha256=bw.digest;stage("workflow-invariants","PASS");
  const ai=decode(input.baselineIR),bi=decode(input.candidateIR),aIR=ir(ai.value,aw.value,aw.digest),bIR=ir(bi.value,bw.value,bw.digest);requireThat(canonical(aIR.shape)===canonical(bIR.shape)&&ai.value.ix_source===bi.value.ix_source,"GRAPH_STRUCTURE_CHANGED");result.proofs.baseline_ir_sha256=ai.digest;result.proofs.candidate_ir_sha256=bi.digest;stage("IR","PASS",{baseline_fully_typed:aIR.fullyTyped,candidate_fully_typed:bIR.fullyTyped,baseline_provenance_verified:aIR.provenanceVerified,candidate_provenance_verified:bIR.provenanceVerified});if(!aIR.fullyTyped||!bIR.fullyTyped)hold("PARTIAL_TYPE_COVERAGE");if(!aIR.provenanceVerified||!bIR.provenanceVerified)hold("IR_PROVENANCE_PARTIAL");
  if(ai.value.catalog_sha256!==bi.value.catalog_sha256)hold("CATALOG_CHANGED");
  const ad=decode(input.baselineReceipt),a=receipt(ad.value,aw.digest,ai.digest);requireThat(a.status==="completed","BASELINE_NONTERMINAL");result.proofs.baseline_receipt_sha256=ad.digest;stage("baseline-receipt","PASS",{provenance:"caller-pinned bytes, not independent signature or raw execution verification",mode:a.mode});
  if(!input.candidateReceipt){hold("CANDIDATE_ABSENT");stage("candidate-receipt","HOLD");return result}
  const bd=decode(input.candidateReceipt),b=receipt(bd.value,bw.digest,bi.digest);result.proofs.candidate_receipt_sha256=bd.digest;
  requireThat(a.mode===b.mode&&a.case_sha256===b.case_sha256&&a.environment_sha256===b.environment_sha256,"CASE_OR_ENVIRONMENT_CHANGED");
  if(b.status!=="completed"){hold(b.status==="pending"?"CANDIDATE_PENDING":"CANDIDATE_FAILED");stage("candidate-receipt","HOLD");return result}
  requireThat(a.artifact_sha256!==b.artifact_sha256&&ad.digest!==bd.digest,"RELABELED_BASELINE");stage("candidate-receipt","PASS",{mode:b.mode});
  if(a.metrics==null||b.metrics==null||metrics.some(k=>a.metrics[k]==null||b.metrics[k]==null)){hold("REQUIRED_METRIC_MISSING");stage("budget","HOLD");return result}
  const exceeded=metrics.some(k=>b.metrics[k]>policy.budgets[k]);stage("budget",exceeded?"FAIL":"PASS",{observed:b.metrics,limits:policy.budgets});if(exceeded)hold("COMPARE_BUDGET_EXCEEDED");
  if(!input.quality){hold("QUALITY_NOT_MEASURED");stage("quality","HOLD");return result}
  const q=decode(input.quality),score=quality(q.value,a,b,policy.minimum);result.proofs.quality_sha256=q.digest;stage("quality",score.pass?"PASS":"FAIL",{delta:score.delta,source:"caller-pinned quality declaration"});if(!score.pass)hold("QUALITY_REGRESSION");
  if(result.reasons.length===0){result.verdict=b.mode==="synthetic"?"SYNTHETIC_REVIEW_CANDIDATE":"CALLER_ATTESTED_REVIEW_CANDIDATE";stage("human-review","REQUIRED",{note:"No signature, no actual execution authentication, no execution permission"});}
  return result;
 }catch(e){result.verdict="REJECTED";hold(e instanceof Error?e.message:"INVALID");stage("validation","FAIL");return result}
}
