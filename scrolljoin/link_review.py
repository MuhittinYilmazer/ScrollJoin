"""Review witnessed XY links offline and export one CT-checked constraint."""
import argparse
import hashlib
import json
from pathlib import Path
from uuid import uuid4

import numpy as np

from .links import LinkField, first_per_tip, propose
from .ribbon import _read
from .ribbon_review import _clip


def _stamp(key, link, a, b):
    details = [key, link.row, link.side, link.recipient, link.first, link.last,
               link.length, a.tolist(), b.tolist(),
               [[w.plane, w.row, w.first, w.last] for w in link.witnesses], link.path.round(6).tolist(),
               link.back.round(6).tolist()]
    return hashlib.sha256(json.dumps(details, allow_nan=False).encode()).hexdigest()[:20]


def _view(slab, link, key, ct=None):
    a, b = link.observed(slab)
    corridor = np.vstack((a, link.path, b))
    planes = []
    for plane, (z, lines, _) in enumerate(slab):
        view = dict(z=z, traces=_clip(lines, corridor))
        for w in link.witnesses:
            if w.plane == plane:
                lo, hi = sorted((w.first, w.last))
                view.update(row=w.row, distance=w.distance,
                            witness=lines[w.row][lo:hi+1].tolist())
        if ct is not None:
            from .backdrop import backdrop
            # The backdrop reader accepts a 257-sample box. Repeating the
            # last position preserves the exact bounding box of these data.
            box = np.pad(corridor, ((0, 257-len(corridor)), (0, 0)), mode='edge')
            view['ct'] = backdrop({'path': box, 'z': z}, ct)
        planes.append(view)
    return dict(row=link.row, side=link.side, recipient=link.recipient,
                first=link.first, last=link.last, error=link.error, length=link.length,
                origin=a.tolist(), destination=b.tolist(), planes=planes,
                path=link.path.tolist(), back=link.back.tolist(), gap=link.gap,
                stamp=_stamp(key, link, a, b))


def export(slab, key, row, side, stamp, *, checked):
    """Recompute a witnessed link and save only the two measured intervals."""
    if checked is not True:
        raise ValueError('Inspect the complete link on the source CT before export')
    links, _ = LinkField(slab).candidates([(row, side)])
    choices = first_per_tip(link for link in links if link.passes)
    if not choices:
        raise ValueError('No witnessed link at this tip')
    link = choices[0]
    a, b = link.observed(slab)
    if _stamp(key, link, a, b) != stamp:
        raise ValueError('Changed data or review code. Review the link again')
    z = int(slab[2][0])
    points = {str(i): {'p': [float(x), float(y), z]}
              for i, (y, x) in enumerate(np.vstack((a, b)), start=1)}
    return {
        'vc_pointcollections_json_version': '1',
        'collections': {'1': {
            'name': f'ScrollJoin reviewed link Z{z} rows {row} and {link.recipient}',
            'uuid': str(uuid4()), 'metadata': {'winding_is_absolute': False},
            'points': points,
        }},
    }


def page(slab, key, *, limit=512, count=6, residual=True, ct=None):
    """Prepare an offline queue. The returned HTML contains private geometry."""
    if count < 1:
        raise ValueError('Use a positive count')
    links = propose(slab, limit=limit, residual=residual)[:count]
    if not links:
        raise ValueError('No witnessed links. Increase the tip limit or change slab')
    cases = [_view(slab, link, key, ct) for link in links]
    payload = json.dumps(cases, allow_nan=False, separators=(',', ':')).replace('<', r'\u003c')
    return _PAGE.replace('__LINKS__', payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    queue = commands.add_parser('queue')
    queue.add_argument('--count', type=int, default=6)
    queue.add_argument('--limit', type=int, default=512, help='Maximum sampled tips')
    queue.add_argument('--all-tips', action='store_true',
                       help='Also include tips passing a Flow 0.4 gate')
    queue.add_argument('--ct', type=Path, help='Matching ZYX volume as Zarr or .npy')
    save = commands.add_parser('export')
    save.add_argument('--row', type=int, required=True)
    save.add_argument('--side', type=int, choices=(0, 1), required=True)
    save.add_argument('--match', required=True)
    save.add_argument('--checked-ct', action='store_true', required=True,
                      help='I verified both intervals, the entire gap and the frame on CT')
    for command in queue, save:
        command.add_argument('slab', type=Path)
        command.add_argument('-o', '--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output path')
    key = hashlib.sha256(args.slab.read_bytes()).hexdigest()
    try:
        slab = _read(args.slab)
        if args.command == 'queue':
            result = page(slab, key, count=args.count, limit=args.limit,
                          residual=not args.all_tips, ct=args.ct)
        else:
            doc = export(slab, key, args.row, args.side, args.match, checked=args.checked_ct)
            result = json.dumps(doc, indent=2, allow_nan=False)+'\n'
    except ValueError as error:
        parser.error(str(error))
    with args.output.open('x', encoding='utf-8') as out:
        out.write(result)


_PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>ScrollJoin · Review a measured link</title>
<style>
:root{color-scheme:dark;--mint:#84eaca;--gold:#ffd183;--rose:#ff94ac;--blue:#8fbfff;--rule:#36434b}
*{box-sizing:border-box}body{margin:0;background:#10181d;color:#f1f2ed;font:16px/1.5 system-ui,sans-serif}
main{max-width:1040px;margin:auto;padding:clamp(16px,4vw,42px)}
header,section,footer{display:flex;align-items:center;gap:.8rem;flex-wrap:wrap}
header,footer{justify-content:space-between;padding:.8rem 0;border-bottom:1px solid var(--rule)}
b,output,code{font:600 13px/1.6 ui-monospace,monospace}h1{font:normal clamp(27px,4vw,42px)/1.2 Georgia,serif;margin:.6em 0 .25em}
p{color:#c1cdd1;margin:.25rem 0 1rem;max-width:80ch}button,select{font:inherit;cursor:pointer;background:#24343e;border:1px solid #536877;border-radius:5px;padding:.35em .6em;max-width:100%}
section{margin:.8rem 0;font-size:14px}label{cursor:pointer;display:inline-flex;align-items:center;gap:.25rem}input{accent-color:var(--mint)}
svg{width:100%;height:clamp(235px,40vw,420px);background:#080e12;border:1px solid var(--rule);border-radius:7px;display:block}
#pos{flex:1;min-width:115px}#meta{color:var(--mint)}code{display:block;overflow-wrap:anywhere;margin:.75rem 0;color:var(--mint)}
</style></head>
<body><main>
<header><b>SCROLLJOIN &nbsp;/&nbsp; PRIVATE LINK REVIEW</b><select id="case" aria-label="Link"></select></header>
<h1 id="title"></h1><p id="info"></p>
<section>
<select id="plane" aria-label="Trace and CT depth"></select>
<label style="color:var(--blue)"><input id="obs" type="checkbox" checked>Measured intervals</label>
<label style="color:var(--gold)"><input id="walk" type="checkbox" checked>Flow</label>
<label style="color:var(--rose)"><input id="return" type="checkbox">Return</label>
<label style="color:var(--mint)"><input id="witness" type="checkbox" checked>Witness</label>
<label><input id="traces" type="checkbox" checked>Traces</label>
<label id="ctToggle"><input id="ct" type="checkbox" checked>CT</label>
</section>
<svg id="map" role="img" aria-label="Measured intervals and proposed continuation over selected depth"></svg>
<footer><button id="zoom">Inspect</button><input type="range" min="0" id="pos" aria-label="Position along link"><output id="loc"></output></footer>
<p id="meta"></p><p id="context"></p>
<b>EXPORT ONLY AFTER CT REVIEW</b>
<p>Verify the complete interval between both blue traces on the original CT and check the coordinate scale. Skip ambiguous links. Export includes only blue observations in the center plane.</p>
<code id="command"></code>
</main><script>
const data=__LINKS__,el=id=>document.getElementById(id),map=el('map');
const option=(box,value,label)=>{const o=document.createElement('option');o.value=value;o.textContent=label;el(box).appendChild(o)};
const mark=(tag,attrs)=>{const n=document.createElementNS('http://www.w3.org/2000/svg',tag);
  for(const [k,v] of Object.entries(attrs))n.setAttribute(k,v);map.appendChild(n)};
function line(points,color,width,dash='none'){
  if(points&&points.length>1)mark('polyline',{points:points.map(([y,x])=>x+','+y).join(' '),fill:'none',stroke:color,
    'stroke-width':width,'stroke-dasharray':dash,'stroke-linejoin':'round','vector-effect':'non-scaling-stroke'})
}
let c,zoom=false;
function draw(){
  map.replaceChildren();
  const p=c.planes[Number(el('plane').value)],i=Number(el('pos').value),[y,x]=c.path[i];
  const all=c.path.concat(c.origin,c.destination),yy=all.map(r=>r[0]),xx=all.map(r=>r[1]);
  const x0=Math.min(...xx)-22,y0=Math.min(...yy)-22;
  const box=zoom?[x-60,y-46,120,92]:[x0,y0,Math.max(...xx)-x0+22,Math.max(...yy)-y0+22];
  map.setAttribute('viewBox',box.join(' '));
  if(p.ct&&el('ct').checked)mark('image',{x:p.ct.x,y:p.ct.y,width:p.ct.w,height:p.ct.h,href:p.ct.uri,preserveAspectRatio:'none',opacity:.85});
  if(el('traces').checked)for(const s of p.traces)line(s,'#606e7c',1.25);
  if(el('witness').checked)line(p.witness,'#84eaca',3);
  if(el('return').checked)line(c.back,'#ff94ac',3);
  if(el('walk').checked)line(c.path,'#ffd183',2.3,'7 4');
  if(el('obs').checked)for(const s of [c.origin,c.destination]){
    line(s,'#8fbfff',4);
    for(const [cy,cx] of s)mark('circle',{cx,cy,r:zoom ? .8 : 1.2,fill:'#b8dbff'})
  }
  mark('circle',{cx:x,cy:y,r:zoom?1.5:2.5,fill:'#ffd183',stroke:'#16212b','stroke-width':.5});
  el('zoom').textContent=zoom?'Overview':'Inspect';
  el('loc').textContent='X '+x.toFixed(1)+'  Y '+y.toFixed(1)+'  ·  '+4*i+' / '+c.length+' vx';
  el('meta').textContent='Z '+p.z+'  ·  '+(p.witness?'Witness row '+p.row+'   ·   max distance '+p.distance.toFixed(2)+' vx':
      p===c.planes[2]?'Center plane':'No full witness on this plane');
}
function choose(){
  c=data[Number(el('case').value)];zoom=false;
  el('title').textContent='Row '+c.row+' to row '+c.recipient;
  el('info').textContent='Center Z '+c.planes[2].z+'  ·  '+c.length+' voxels  ·  Maximum return error '+c.error.toFixed(2)+' voxels. '+
    (c.gap?'Five samples spanning 16 voxels lack center observations within six voxels.':'The two measured traces are in separate components.');
  el('ctToggle').hidden=!c.planes[2].ct;
  el('context').textContent='Changing Z moves '+(c.planes[2].ct?'the local CT, traces and witness. ':'the traces and witness. No CT included. ')+
    'The blue measurements and both walks stay at center Z. A witness uses the same machine observations as Flow.';
  el('plane').replaceChildren();
  c.planes.forEach((p,i)=>option('plane',i,'Z '+p.z+(p.witness?' · witness':i===2?' · center':'')));
  el('plane').value='2';el('pos').max=c.path.length-1;el('pos').value=(c.path.length-1)/2;
  el('command').textContent='--row '+c.row+' --side '+c.side+' --match '+c.stamp;
  draw()
}
data.forEach((q,i)=>option('case',i,(i+1)+' / '+data.length+'   ·   Rows '+q.row+' and '+q.recipient));
el('case').value='0';el('case').onchange=choose;el('zoom').onclick=()=>{zoom=!zoom;draw()};
for(const id of ['pos','plane','obs','walk','return','witness','traces','ct'])el(id).oninput=draw;
choose()
</script></body></html>"""


if __name__ == '__main__':
    main()
