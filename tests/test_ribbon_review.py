import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scrolljoin.ribbon import TraceField
from scrolljoin.ribbon_review import example, export, near, proposal, view, write_html


def slab(short=False):
    line = np.column_stack([np.full(601, 30), np.arange(0,1202,2)])
    return [(8*i, [line[:110], line[126:]] if short and i==2 else [line], None)
            for i in range(5)]


class TestReview(unittest.TestCase):
    def test_select_by_coordinate(self):
        planes = slab()
        field = TraceField(planes)
        self.assertEqual(near(planes, field, [30,96], [30,80]), (0,40,-1))
        for args in [([42,64],[42,80]), ([35,80],[30,80]), ([30,80],[30,80])]:
            with self.assertRaises(ValueError):
                near(planes, field, *args)
        with self.assertRaises(ValueError):
            proposal(planes,0,2,1)

    def test_group_sources_at_shared_vertices(self):
        from scrolljoin.ribbon_review import group_sources
        lines = [np.array([[1, 2], [3, 4], [3, 4]]), np.array([[3, 4], [5, 6]])]
        group = [dict(y=y, x=x) for y, x in [(1, 2), (3, 4), (5, 6), (5, 7)]]
        self.assertEqual(group_sources(lines, [group]), [[[0], [0, 1], [1], []]])
        planes = slab()
        case = proposal(planes, 0, 10, 1)
        indexed = view(planes, case, tree=TraceField(planes).trees[2])
        self.assertEqual(indexed['group_sources'], [[[0]] * 33])
        self.assertEqual(indexed['stamp'], case['stamp'])

    def test_long_track(self):
        planes = slab()
        case = proposal(planes,0,10,1)
        self.assertEqual(case['source'], 'track')
        doc = export(planes,case,0,256,True,case['stamp'])
        pts = doc['collections']['1']['points']
        self.assertEqual(pts['1']['p'],[20.,30.,16.])
        self.assertEqual(len(pts),33)
        self.assertNotIn('wind_a',json.dumps(doc))
        for ok, stamp in [(True, 'stale'), (False, case['stamp'])]:
            with self.assertRaises(ValueError):
                export(planes,case,0,256,ok,stamp)

    def test_short_track_and_split(self):
        planes = slab(True)
        case = proposal(planes,0,10,1)
        self.assertEqual(case['source'],'ribbon')
        self.assertEqual(len(case['groups']),2)
        g = case['groups'][0]
        self.assertTrue(case['passes'])
        with self.assertRaises(ValueError):
            export(planes,case,0,256,True,case['stamp'])
        with self.assertRaises(ValueError):
            export(planes,dict(case,passes=False),0,g[-1]['index'],True,case['stamp'])
        self.assertEqual(len(view(planes,case)['planes'][2]),2)

    def test_flank_overlay_is_display_only(self):
        from scrolljoin.flanks import Flanks
        planes = slab(True)
        case = proposal(planes, 0, 10, 1)
        shown = view(planes, case, flanks=Flanks(planes))
        self.assertTrue(shown['flanks'])
        self.assertNotIn('flanks', case)
        self.assertEqual(case['groups'], shown['groups'])
        self.assertEqual(case['stamp'], shown['stamp'])

    def test_demo_and_template(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)/'offline.html'
            data = [example()]
            self.assertTrue(data[0]['passes'])
            write_html(out,data,'demo')
            self.assertNotIn('__REVIEW_PAYLOAD__',out.read_text(encoding='utf8'))
            with self.assertRaises(FileExistsError):
                write_html(out,data,'demo')

    def test_preferred_group_and_prefix_disagreement(self):
        from scrolljoin.ribbon import _Section
        from scrolljoin.ribbon_review import continuation_group
        from scrolljoin.ribbon_examples import group_test
        line = np.column_stack([np.zeros(1200), np.arange(1200)])
        sec = _Section([line])
        seed = sec.seeds[0]
        path = sec.tree.data[seed + 4*np.arange(257)]
        groups = [[dict(index=i,y=0.,x=seed+i*4.) for i in range(k,k+32,8)]
                  for k in [0,48,96]]
        self.assertEqual(continuation_group(groups,200),1)
        self.assertIsNone(continuation_group(groups,480))
        report = group_test(groups,200,sec,seed,path)
        self.assertEqual(report['points_and_prefix'],1)
        self.assertEqual(report['spans_end'],1)
        path[20,0] = 10.
        report = group_test(groups,200,sec,seed,path)
        self.assertEqual(report['points_agree'],1)
        self.assertEqual(report['points_and_prefix'],0)
