// Exercise an offline link queue with a minimal DOM, without exposing geometry.
const vm = require('node:vm'), fs = require('node:fs'), assert = require('node:assert/strict');
const html = fs.readFileSync(process.argv[2], 'utf8');
function node() {
  return {children:[],attrs:{},checked:true,value:'',textContent:'',
    appendChild(c){this.children.push(c)},replaceChildren(){this.children=[]},
    setAttribute(k,v){this.attrs[k]=v}};
}
const ids = new Map(Array.from(html.matchAll(/ id="(\w+)"/g), m=>[m[1],node()]));
const get = id=>ids.get(id);
const document = {getElementById:get,createElement:node,createElementNS:node};
const ctx = vm.createContext({document});
vm.runInContext(html.split('<script>')[1].split('</script>')[0],ctx);
const links=vm.runInContext('data',ctx);
for(const [i,link] of links.entries()){
  get('case').value=String(i);get('case').onchange();
  assert.ok(get('title').textContent.includes(String(link.recipient)));
  assert.ok(get('command').textContent.includes('--match '+link.stamp));
  assert.equal(get('plane').value,'2');
  assert.equal(get('plane').children.length,5);
  const box=get('map').attrs.viewBox;
  get('zoom').onclick();
  assert.notEqual(box,get('map').attrs.viewBox);
  for(const [j,plane] of link.planes.entries()){
    get('plane').value=String(j);get('plane').oninput();
    if(plane.ct)assert.ok(get('map').children.some(n=>n.attrs.href===plane.ct.uri));
    assert.equal(get('meta').textContent.includes('Witness row'),!!plane.witness);
    for(const t of [0,link.path.length-1]){
      get('pos').value=String(t);get('pos').oninput();
      assert.ok(!/NaN|undefined/.test(get('map').attrs.viewBox+get('loc').textContent));
    }
    for(const id of ['ct','traces','obs','walk','return','witness']){
      get(id).checked=false;get(id).oninput();get(id).checked=true;
    }
  }
}
console.log('Verified link queue, depth selector, zoom, cursor, layers and export arguments.');
