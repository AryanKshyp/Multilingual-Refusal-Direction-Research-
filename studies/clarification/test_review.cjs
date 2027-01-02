// Unit test the standalone editor's script against a tiny in-memory DOM. No browser.
const work=process.env.VOICE_WORK||"private/work";
const fs=require("node:fs"),vm=require("node:vm");
const page=fs.readFileSync(work+"/review-spans.html","utf8");
const script=page.split("<script>")[1].split("</script>")[0];
const nodes={}, noop=()=>{}, saved=[];
function element(id){return nodes[id]??={setAttribute:noop,style:{},options:[],add(o){this.options.push(o)},clientWidth:900,clientHeight:220,
 getContext:()=>({fillRect:noop,fillText:noop,scale:noop}),click(){this.onclick?.()},getBoundingClientRect:()=>({left:0,width:900}),setPointerCapture:noop}}
const ctx={atob,Blob,document:{getElementById:element,querySelectorAll:()=>[],createElement:()=>({click:noop})},Option:class{constructor(t,v){this.text=t;this.value=v}},
 URL:{createObjectURL:b=>{saved.push(b);return "blob:mock"}},setTimeout:noop,
 window:{},confirm:()=>true,alert:t=>{throw Error(t)},console,assert:require("node:assert/strict")};
const tests=`
assert.equal(rows.length,48);assert.equal(el("pick").options.length,48);
assert.equal(el("progress").textContent,"0 / 48 reviewed · 22 flagged left");
const first=current().target.slice();
canvas.onpointerdown({clientX:100,pointerId:1});canvas.onpointermove({clientX:330});canvas.onpointerup();
assert.notDeepEqual(current().target,first);el("restore").click();assert.deepEqual(current().target,first);
el("flag").click();assert.equal(ix,1);el("prev").click();assert.equal(ix,0);
for(let i=0;i<48;i++){assert.equal(ix,i);assert.ok(valid(rows[i]));el("accept").click()}
assert.equal(el("progress").textContent,"48 / 48 reviewed · 0 flagged left");
el("save").click();
`;
vm.runInNewContext(script+"\n"+tests,ctx);
(async()=>{
 const data=JSON.parse(await saved[0].text());
 const drafts=JSON.parse(fs.readFileSync(work+"/spans.auto.json","utf8"));
 if(Object.keys(data).length!==48)throw Error("Export count");
 for(let [k,m] of Object.entries(data)){
   if(!m.reviewed)throw Error("Review progress");
   delete m.reviewed;require("node:assert/strict").deepEqual(m,drafts[k]);
 }
 await nodes.load.onchange({target:{files:[saved[0]]}});
 console.log("PASS: 48 rows, edit, restore, navigation, flags, review, JSON export and import (DOM stub). No files saved.");
})().catch(e=>{console.error(e);process.exitCode=1})
