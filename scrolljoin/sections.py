"""Download the registered 0.5 sections into a fresh directory outside the repository."""
import argparse
from pathlib import Path

from . import native, paris
from .source import VOLUMES

# Fixed snapshot from the public S3 listing, without the alternate -t2 meshes.
SEGMENTS = {
    'PHerc0139': (
        '20250108000004-w029_2025010827',
        '20250108000005-w030_2025010818',
        '20250223000000-w059_2025022312',
        '20250831000000-w040_2025083102',
        '20251226000000-w055_2025122611',
        '20260108000000-w041_2026010816',
        '20260112000000-w043_2026011217',
        '20260115000000-w044_2026011522',
        '20260115000001-w056_2026011514',
        '20260126000000-w045_2026012619',
        '20260127000000-w057_2026012713',
        '20260130000000-w031_2026013019',
        '20260203000000-w032_2026020303',
        '20260206000000-w042_2026020613',
        '20260206000001-w047_2026020613',
        '20260206000002-w054_2026020617',
    ),
    'PHerc0814': (
        '20250928235953-auto_grown_20250928235953722',
        '20250928235954-auto_grown_20250928235953722_copy',
        '20250929040153-auto_grown_20250929040153260',
        '20250930083742-auto_grown_20250930083742882',
        '20251001060526-auto_grown_20251001060526760',
        '20260225160055-auto_grown_20260225160055913',
        '20260226000000-46527_2um_try2',
        '20260226110425-auto_grown_20260226110425097_abf',
    ),
}
CENTERS = {
    'Paris4': (
        7284, 7468, 7596, 7780, 7940, 8052, 8196, 8380, 8812,
        9252, 9476, 9828, 10556, 11500, 11604, 11772, 12204, 12660,
        13204, 13572, 13860, 14468, 14780, 15180, 16164, 16500, 16684,
        16980, 17060, 17140, 17396,
    ),
    'PHerc0139': (
        4876, 5260, 5396, 5676, 5924, 6084, 6316, 6500, 6732,
        6860, 7252, 7364, 7460, 7748, 7996,
    ),
    'PHerc0814': (
        4620, 4988, 5132, 5276, 5420, 5564, 5708, 5852,
    ),
}

EXTRA_MESHES = (
    '20260210000000-w058_2026021020',
    '20260215000000-w024_2026021572',
    '20260219000000-w033_2026021913',
    '20260219000001-w048_2026021912',
    '20260220000000-w053_2026022021',
    '20260227000000-w052_2026022705',
    '20260302000000-w039_2026030210',
    '20260302000001-w050_2026030220',
    '20260303000000-w034_2026030317',
    '20260306000000-w038_2026030608',
    '20260306000001-w051_2026030600',
    '20260310000000-w037_2026031015',
    '20260311000000-w023_202603112281',
    '20260316000000-w036_2026031607',
    '20260317000000-w035_2026031718',
    '20260318000000-w049_20260318',
    '20260325000000-w046_20260325',
    '20260422000000-title_2026042222_zmid_flatboi',
)
EXTRA_CENTERS = {
    'Paris4': (
        8500, 9724, 10292, 10644, 11092, 11316, 11940, 12580,
        12740, 13148, 13260, 13404, 14260, 14412, 14532, 15220,
        16124, 16236, 16444, 16540, 16644, 16724, 16812, 17020,
        17100,
    ),
    'PHerc0139': (
        4724, 5788, 6908, 7620, 7940, 9300, 9412, 9524,
        9636, 9748, 9868, 9980, 10092, 10204, 10316, 10428,
        10540,
    ),
}


def sources(scan, followup=False):
    names = EXTRA_MESHES if followup else SEGMENTS[scan]
    for i, name in enumerate(names):
        stem = f'{name[:14]}-on-{VOLUMES[scan]}-9.362um.tifxyz'
        yield i, f'{native.ROOT}{scan}/segments/{name}/mesh/{stem}/'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scan', choices=sorted(CENTERS))
    parser.add_argument('folder', type=Path)
    parser.add_argument('--reuse-patches', action='store_true',
                        help='Skip the six shared Paris 4 meshes if you already have them.')
    parser.add_argument('--diversity', action='store_true',
                        help='Fetch the later coverage study, a different set of sections.')
    args = parser.parse_args()
    centers = EXTRA_CENTERS if args.diversity else CENTERS
    if args.scan not in centers:
        parser.error('No coverage study on this scan')
    if args.scan == 'Paris4':
        args.folder.mkdir(parents=True, exist_ok=False)
        paris.fetch(args.folder, centers[args.scan], meshes=not args.reuse_patches)
    else:
        native.acquire_at(args.folder, args.scan, sources(args.scan, args.diversity),
                          centers[args.scan])


if __name__ == '__main__':
    main()
