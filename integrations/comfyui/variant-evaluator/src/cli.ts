import {lstatSync,readFileSync} from "node:fs";
import {resolve} from "node:path";
import {evaluate,requireThat,type Input,type Inputs} from "./evaluator.ts";
const names=["policy","proposal","baselineWorkflow","candidateWorkflow","baselineIR","candidateIR","baselineReceipt","candidateReceipt","quality"];
function read(path:string,expected:string):Input{requireThat(!!path&&!!expected,"FILE_AND_DIGEST");const st=lstatSync(path);requireThat(st.isFile()&&!st.isSymbolicLink()&&st.size>=2&&st.size<=2097152,"FILE_BOUNDS");const b=readFileSync(path);requireThat(b.length===st.size,"FILE_CHANGED");return {bytes:b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength),expected_sha256:expected}}
async function main(){
 const argv=process.argv.slice(2),args:Record<string,string>={};for(let i=0;i<argv.length;i+=2){const k=argv[i].slice(2),v=argv[i+1];requireThat(argv[i].startsWith("--")&&(names.includes(k)||k.endsWith("-sha")&&names.includes(k.slice(0,-4)))&&!!v&&!Object.hasOwn(args,k),"ARGUMENTS");args[k]=v}
 const values:Record<string,Input>={};for(const n of names){const p=args[n],h=args[n+"-sha"];requireThat(Boolean(p)===Boolean(h),"PARTIAL_PAIR");if(p)values[n]=read(resolve(p),h);else requireThat(n==="candidateReceipt"||n==="quality","MISSING_REQUIRED_INPUT")}
 const result=await evaluate(values as Inputs);process.stdout.write(JSON.stringify(result,null,2)+"\n");if(result.verdict==="REJECTED")process.exitCode=2;
}
main().catch(e=>{process.stdout.write(JSON.stringify({schema:"ix.variant.evaluation.v1",mode:"compare-only",verdict:"REJECTED",execution_authorized:false,apply_authorized:false,promotion:"HOLD",automatic_actions:[],reasons:[e instanceof Error?e.message:"INVALID"]})+"\n");process.exitCode=2})
