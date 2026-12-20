"""Review and checked-CT export over private synthetic XY tracks."""
import json
import unittest

import numpy as np

from scrolljoin.link_review import export, page


def slab():
    x = np.arange(0, 802, 2)
    track = np.column_stack((np.full_like(x, 40), x))
    return [(z, [track[:65], track[93:]] if z == 16 else [track], None)
            for z in (0, 8, 16, 24, 32)]


def render(data, **kwargs):
    doc = page(data, 'test', residual=False, count=1, **kwargs)
    return json.loads(doc.split('const data=')[1].split(',el=id')[0])[0]


class TestLinkReview(unittest.TestCase):
    def test_export_recomputes_two_measured_intervals_only(self):
        data = slab()
        c = render(data)
        self.assertEqual(c['length'], 128)
        self.assertEqual(c['planes'][2]['z'], 16)
        self.assertNotIn('witness', c['planes'][2])
        self.assertIn('witness', c['planes'][1])
        args = c['row'], c['side'], c['stamp']
        result = export(data, 'test', *args, checked=True)
        self.assertEqual(result['vc_pointcollections_json_version'], '1')
        points = result['collections']['1']['points']
        self.assertEqual([v['p'] for v in points.values()],
                         [[x, y, 16] for y, x in c['origin'] + c['destination']])
        self.assertNotIn('wind_a', json.dumps(result))
        with self.assertRaises(ValueError):
            export(data, 'test', *args, checked=False)
        with self.assertRaises(ValueError):
            export(data, 'changed', *args, checked=True)
        with self.assertRaises(ValueError):
            export(data, 'test', 0, 0, c['stamp'], checked=True)

    def test_full_five_plane_ct_and_invalid_frame(self):
        try:
            import PIL
        except ImportError:
            self.skipTest('Requires the optional CT image dependency')
        image = np.zeros((33, 82, 802), np.uint8)
        c = render(slab(), ct=image)
        for plane in c['planes']:
            self.assertTrue(plane['ct']['uri'].startswith('data:image/png;base64,'))
        with self.assertRaises(ValueError):
            render(slab(), ct=image[:, :, :100])


if __name__ == '__main__':
    unittest.main()
