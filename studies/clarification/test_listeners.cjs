const work=process.env.VOICE_WORK||"private/work";
// Test UI and export locally using stubbed media events and a minimal DOM.
const assert=require("node:assert/strict"),fs=require("node:fs"),vm=require("node:vm");
const runs=[];
async function test(j){
 const dir=work+"/listen_"+j+"/";
 const script=fs.readFileSync(dir+"listener-"+j+".html","utf8").split("<script>")[1].split("</script>")[0];
 const elements={},saved=[],downloads=[];
 function node(){return {children:[],append(b){this.children.push(b)},replaceChildren(){this.children=[]},remove(){},
  click(){if(this.disabled)return;if(this.download)downloads.push(this.download);return this.onclick?.()},setAttribute(k,v){this[k]=v},play:async()=>{}}}
 const $=id=>elements[id]??=node();
 const context=vm.createContext({document:{body:node(),createElement:node,getElementById:$},window:{},Blob,confirm:()=>true,
   URL:{createObjectURL(b){saved.push(b);return "blob:test"},revokeObjectURL(){}},setTimeout:()=>{}});
 const run=js=>vm.runInContext(js,context);
 run(script);
 assert.equal(run("rows.length"),24);
 assert.equal(run("asTSV()").replaceAll("\r\n","\n"),fs.readFileSync(dir+"ratings.tsv","utf8").replaceAll("\r\n","\n"));
 for(let i=0;i<24;i++){
   assert.equal(run("answers.length"),i);
   assert.ok($("next").disabled);
   const body=Buffer.from($("sound").src.split(",")[1],"base64");
   assert.ok(body.equals(fs.readFileSync(dir+run("rows["+i+"].id")+".wav")));
   await $("play").click();assert.ok($("play").disabled);$("sound").onended();
   assert.ok($("play").disabled);
   for(const id of ["names","word","cue","level"]){
     assert.ok($("next").disabled);
     const opts=$(id).children;opts[i%opts.length].click()
   }
   assert.equal($("next").disabled,false);$("next").click();
   if(i===8){
     $("save").click();assert.equal(downloads[0],"progress_"+j+".tsv");
     run("answers=[];draw()");
     await $("file").onchange({target:{files:[saved[0]]}});
     assert.equal(run("answers.length"),9);
   }
 }
 assert.equal($("end").hidden,false);$("finish").click();
 assert.equal(downloads[1],"ratings_"+j+".tsv");const result=await saved[1].text();
 context.testText=result;
 assert.equal(run("parse(testText).length"),24);
 assert.throws(()=>run('parse(testText.replace(rows[0].audio_digest,"stale"))'),/Different listener/);
 runs.push({context,result});
}
(async()=>{
 for(let j of [1,2])await test(j);
 runs[1].context.other=runs[0].result;
 assert.throws(()=>vm.runInContext("parse(other)",runs[1].context),/Different listener/);
 process.stdout.write(JSON.stringify(runs.map(r=>r.result)));
})().catch(e=>{console.error(e.message.slice(0,240));process.exitCode=1});
