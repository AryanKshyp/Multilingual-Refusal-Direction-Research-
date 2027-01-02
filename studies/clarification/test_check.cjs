// Unit test the standalone editor's script against a tiny in-memory DOM. No browser.
const work=process.env.VOICE_WORK||"private/work";
const fs=require("node:fs"),vm=require("node:vm");
const page=fs.readFileSync(work+"/check-boundaries.html","utf8");
const script=page.split("<script>")[1].split("</script>")[0];
const nodes={}, noop=()=>{}, saved=[];
function element(id){return nodes[id]??={setAttribute:noop,style:{},options:[],add(o){this.options.push(o)},clientWidth:900,clientHeight:220,
 getContext:()=>({fillRect:noop,fillText:noop,scale:noop}),click(){this.onclick?.()},getBoundingClientRect:()=>({left:0,width:900}),setPointerCapture:noop}}
const ctx={atob,Blob,document:{getElementById:element,querySelectorAll:()=>[],createElement:()=>({click:noop})},Option:class{constructor(t,v){this.text=t;this.value=v}},
 URL:{createObjectURL:b=>{saved.push(b);return "blob:mock"}},setTimeout:noop,
 window:{},confirm:()=>true,alert:t=>{throw Error(t)},console,assert:require("node:assert/strict")};
const tests=`
assert.equal(rows.length,48);assert.equal(el("pick").options.length,48);
assert.equal(ix,47);assert.equal(el("progress").textContent,"1 clip needs your check");
assert.ok(rows.every(r=>valid(r)&&!marks[r.id].reviewed));
assert.equal(rows.filter(r=>flags[r.id].length).length,1);
assert.ok(rows[ix].target);assert.equal(rows[ix].filler,"ज़रा");
const p=current().target[0];assert.equal(current().filler[1],p);
el("earlier").click();assert.equal(current().target[0],p-160);assert.equal(current().filler[1],p-160);
el("later").click();assert.equal(current().target[0],p);
el("earlier").click();el("restore").click();assert.equal(current().filler[1],p);assert.equal(current().target[0],p);
el("next").click();assert.equal(ix,0);el("flag").click();assert.equal(ix,47);
el("later").click();el("accept").click();assert.equal(ix,47);assert.equal(el("flag").disabled,true);
assert.equal(el("progress").textContent,"Check complete · Export spans.json");
assert.equal(el("save").disabled,false);el("save").click();el("undo").click();
assert.equal(el("flag").disabled,false);el("restore").click();el("prev").click();
`;
vm.runInNewContext(script+"\n"+tests,ctx);
(async()=>{
 const data=JSON.parse(await saved[0].text());
 const drafts=JSON.parse(fs.readFileSync(work+"/spans.auto.json","utf8"));
 const assert=require("node:assert/strict");
 assert.equal(Object.keys(data).length,48);
 let id=vm.runInNewContext('rows[47].id',ctx);
 drafts[id].reviewed=true;drafts[id].target[0]+=160;drafts[id].filler[1]+=160;
 assert.deepEqual(data,drafts);
 await nodes.load.onchange({target:{files:[saved[0]]}});
 vm.runInNewContext('assert.equal(ix,47);assert.equal(current().target[0],p+160);assert.equal(current().filler[1],p+160);assert.equal(current().reviewed,true);assert.ok(rows.every(r=>valid(r)));',ctx);
 console.log("PASS: all 48 pairs, one pending clip, join adjustment, reset, navigation, confirmation, undo and export/reload (local DOM stub).");
})().catch(e=>{console.error(e.message.slice(0,250));process.exitCode=1})
