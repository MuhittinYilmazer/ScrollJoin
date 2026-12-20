// Exercise the exact embedded code in the generated demo using a small DOM test double.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = process.argv[2] || 'demo.html';
const html = fs.readFileSync(path, 'utf8');
const ids = new Map();
function element(){
  return {style:{}, checked:false, children:[], value:'', textContent:'',
    classList:{toggle(){}},setAttribute(){},appendChild(child){this.children.push(child)},
    replaceChildren(){this.children=[]}};
}
for (const m of html.matchAll(/ id="([a-z]+)"/g)) ids.set(m[1],element());
const document = {getElementById:id=>ids.get(id),createElementNS:element,addEventListener(){}};
const source = html.split('<script>')[1].split('</script>')[0];
const context = vm.createContext({document,assert});
vm.runInContext(source,context);
vm.runInContext(`
assert.ok($('before').children.length > 5);
assert.ok($('export').disabled);
assert.equal(kept().length,0);
assert.throws(()=>restore({queue:'x',choices:{}}));
assert.throws(()=>restore({queue:data.key,choices:{unknown:'accept'}}));
assert.throws(()=>collections([],1));
assert.throws(()=>collections(data.items,0));
const first=data.items[0];
choose('accept');move(1);choose('reject');move(1);choose('accept');
const state=JSON.parse(JSON.stringify({queue:data.key,choices}));
choose(null);
restore(state);
assert.equal(kept().length,2);
$('scale').value='2';$('scale').oninput();
assert.ok($('export').disabled);
$('verify').checked=true;gate();
assert.equal($('export').disabled,false);
const exp=collections(kept(),2);
assert.equal(exp.vc_pointcollections_json_version,'1');
assert.deepEqual(Object.keys(exp.collections),['1','2']);
assert.deepEqual(Object.keys(exp.collections[1].points),['1','2']);
assert.deepEqual(Object.keys(exp.collections[2].points),['3','4']);
assert.deepEqual(exp.collections[1].points[1].p,first.points[0].map(x=>2*x));
assert.deepEqual(exp.collections[1].points[2].p,first.points[1].map(x=>2*x));
assert.equal(exp.collections[1].points[1].p.length,3);
assert.notEqual(exp.collections[1].uuid,exp.collections[2].uuid);
choose('hold');assert.ok($('export').disabled);
move(-10000);assert.equal(index,0);
move(10000);assert.equal(index,data.items.length-1);
for (const item of data.items){
  assert.equal(item.points.length,2);
  for(let k=0;k<2;k++){
    const [x,y,z]=item.points[k];
    assert.ok(Math.abs(x-item.wings[k][0][0])<.001);
    assert.ok(Math.abs(y-item.wings[k][0][1])<.001);
    assert.equal(z,item.z);
  }
}
`,context);
console.log('OK',path);
