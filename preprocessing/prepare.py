"""Build deterministic, event-level caches without augmentation or split decisions."""
import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np

from core.config import Config
from core.detector import FaceDetector
from .dataset import LABELS
from .features import compute_flow


def select_frames(numbers, onset, apex, offset, length, sampling):
    ids = np.asarray(numbers) if isinstance(numbers, range) else np.array(sorted(set(numbers)), dtype=int)
    ids = ids[(ids >= onset) & (ids <= offset)]
    if not onset <= apex <= offset or length < 2 or len(ids) < 2:
        raise ValueError('Invalid annotation or fewer than two distinct frames')
    if sampling == 'fixed' and len(ids) >= length:
        start = int(np.clip(np.argmin(abs(ids-apex)) - length//2, 0, len(ids)-length))
        return ids[start:start+length]
    if sampling == 'apex' and length >= 3 and onset < apex < offset:
        half = length//2
        # Quadratic spacing increases frame density near the apex.
        targets = np.r_[apex - (apex-onset)*np.linspace(1, 0, half, endpoint=False)**2,
                        apex + (offset-apex)*np.linspace(0, 1, length-half)**2]
    else:
        targets = np.linspace(onset, offset, length)
    right = np.searchsorted(ids, targets).clip(1, len(ids)-1)
    left = right-1
    return np.where(targets-ids[left] <= ids[right]-targets, ids[left], ids[right])


def extract(folder, detector, bounds, cfg):
    files = {}
    for path in folder.iterdir():
        if path.suffix.lower() not in ('.jpg', '.png', '.jpeg', '.bmp'):
            continue
        match = re.search(r'(\d+)$', path.stem)
        if match:
            number = int(match.group())
            if number in files:
                raise ValueError(f'Duplicate frame {number}')
            files[number] = path
    ids = select_frames(files, *bounds, cfg['sequence_length'], cfg['sampling'])
    faces, landmarks = {}, {}
    for i in set(ids):
        frame = cv2.imdecode(np.fromfile(str(files[i]), dtype=np.uint8), cv2.IMREAD_COLOR)
        face, points, _ = detector.detect(frame)
        if face is None:
            raise ValueError(f'No valid alignment for frame {i}')
        faces[i], landmarks[i] = face, points
    images = np.stack([faces[i] for i in ids])
    flows = np.stack([compute_flow(a, b) for a, b in zip(images, images[1:])])
    return dict(images=images, landmarks=np.stack([landmarks[i] for i in ids]),
                flows=flows, frame_ids=ids)


def annotation_file(raw, configured):
    """Prefer the coding workbook bundled with the raw frames."""
    exact = raw / 'CASME2-coding-20140508.xlsx'
    if exact.is_file():
        return exact
    choices = sorted(raw.glob('CASME2-coding*.xlsx'))
    if len(choices) == 1:
        return choices[0]
    if len(choices) > 1:
        raise ValueError('发现多份编码表，请用 --excel 指定要使用的文件')
    if configured.is_file():
        return configured
    raise ValueError(f'缺少情绪编码表，请将 CASME2-coding-20140508.xlsx 放在 {raw} 中')


def build(rows, root, output, detector, cfg, launcher=False):
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f'Use a new --out directory: {output}')
    seen = set()
    subjects = set()
    valid = rejected = 0
    # A new output directory per run prevents mixing two cache versions.
    pending = output/'manifest.incomplete'
    with pending.open('x', encoding='utf-8') as manifest, \
            (output/'rejected.jsonl').open('x', encoding='utf-8') as errors:
        for index, row in enumerate(rows):
            if launcher:
                print(f'预处理进度 {index+1}/{len(rows)}  已写入 {valid} 条，跳过 {rejected} 条', flush=True)
            try:
                subject = f"sub{int(row['Subject']):02d}"
                name = str(row['Filename']).strip()
                if not name or Path(name).name != name or name in ('.', '..'):
                    raise ValueError('Invalid filename')
                key = f'{subject}/{name}'
                if key in seen:
                    raise ValueError('Duplicate event')
                emotion = str(row['Estimated Emotion']).strip().lower()
                label = LABELS.index(emotion)
                bounds = [int(float(row[field])) for field in ('OnsetFrame','ApexFrame','OffsetFrame')]
                features = extract(root/subject/name, detector, bounds, cfg)
            except (ValueError, OverflowError, TypeError, FileNotFoundError, cv2.error) as exc:
                rejected += 1
                errors.write(json.dumps(dict(row=index+2, reason=str(exc)))+'\n')
                continue
            seen.add(key)
            subjects.add(subject)
            cache = f'event_{index:05d}.npz'
            np.savez_compressed(output/cache, **features)
            record = dict(subject=subject, event_id=key, label=label, path=cache,
                          preprocessing_config=cfg, class_names=LABELS)
            manifest.write(json.dumps(record)+'\n')
            valid += 1
    print(f'有效事件 {valid} 条，受试者 {len(subjects)} 人，跳过 {rejected} 条。输出目录 {output}')
    if rejected:
        print(f'跳过原因见 {output / "rejected.jsonl"}')
    if launcher and len(subjects) < 3:
        raise ValueError('有效受试者不足 3 人，无法分别划分训练、验证和测试，请检查原始帧及标注')
    if not valid:
        raise ValueError('No usable events. Check rejected.jsonl and paths.')
    pending.replace(output/'manifest.jsonl')


def main():
    import pandas as pd
    config = Config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, default=config.path('paths','raw_data_dir'))
    parser.add_argument('--excel', type=Path)
    parser.add_argument('--launcher', action='store_true', help='显示进度并检查 LOSO 所需的受试者数量')
    parser.add_argument('--out', type=Path, default=Path('data/cache_v3'))
    parser.add_argument('--sampling', choices=['uniform','apex','fixed'], default='uniform')
    parser.add_argument('--length', type=int, default=config.getint('preprocessing','sequence_length'))
    parser.add_argument('--size', type=int, default=config.getint('preprocessing','image_size'))
    args = parser.parse_args()
    if not args.raw.is_dir() or not any(args.raw.glob('sub[0-9][0-9]')):
        parser.error(f'请检查 {args.raw}，该目录下应直接包含 sub01、sub02 等文件夹')
    if args.length < 2 or args.size < 16:
        parser.error('序列长度至少 2，图像边长至少 16')
    if args.excel is None:
        try:
            args.excel = annotation_file(args.raw, Path(config.path('paths','excel_path')))
        except ValueError as exc:
            parser.error(str(exc))
    print(f'原始帧目录 {args.raw}\n情绪编码表 {args.excel}', flush=True)
    detector = FaceDetector(config, image_size=args.size)
    if not detector.use_dlib:
        parser.error(detector.error)
    table = pd.read_excel(args.excel)
    fields = ['Subject', 'Filename', 'Estimated Emotion', 'OnsetFrame', 'ApexFrame', 'OffsetFrame']
    canonical = {''.join(field.lower().split()): field for field in fields}
    table.columns = [canonical.get(''.join(str(c).lower().split()), c) for c in table.columns]
    missing = set(fields).difference(table.columns)
    if missing:
        parser.error('请核对情绪编码表，缺少列 ' + ', '.join(sorted(missing)))
    cfg = dict(sequence_length=args.length, image_size=args.size, sampling=args.sampling,
               version='aligned-v1')
    build(table.to_dict('records'), args.raw, args.out, detector, cfg, launcher=args.launcher)


if __name__ == '__main__':
    main()
