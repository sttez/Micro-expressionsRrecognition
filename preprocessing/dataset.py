"""One manifest line per event. Augmentation happens after splitting."""
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .features import mirror

LABELS = ['surprise', 'repression', 'happiness', 'disgust', 'others']


def load_manifest(path):
    path = Path(path).resolve()
    records, seen = [], set()
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            item = json.loads(line)
            key = item['event_id']
            cfg = item['preprocessing_config']
            if (key in seen or not item['subject'] or item['label'] not in range(len(LABELS))
                    or item['class_names'] != LABELS or cfg['version'] != 'aligned-v1'
                    or cfg.get('sampling') not in ('uniform', 'fixed', 'apex')
                    or cfg['sequence_length'] < 2 or cfg['image_size'] < 16
                    or (records and records[0]['preprocessing_config'] != cfg)):
                raise ValueError(f'Invalid or duplicate event: {key}')
            seen.add(key)
            item['path'] = str(path.parent / item['path'])
            records.append(item)
    if not records:
        raise ValueError('Empty manifest')
    return records


class EventDataset(Dataset):
    def __init__(self, records, augment=False, sequence_length=32, image_size=128):
        self.records = records
        self.augment = augment
        self.length, self.size = sequence_length, image_size

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        with np.load(row['path'], allow_pickle=False) as event:
            images, points, flows = (event[k].astype(np.float32)
                                     for k in ('images', 'landmarks', 'flows'))
        t, s = self.length, self.size
        if (images.shape != (t, s, s) or points.shape != (t, 68, 2)
                or flows.shape != (t-1, 2, s, s)
                or not all(np.isfinite(x).all() for x in (images, points, flows))):
            raise ValueError(f"Bad feature cache: {row['path']}")
        if self.augment and torch.rand(()).item() < .5:
            images, points, flows = mirror(images, points, flows)
        return (torch.from_numpy(images[:, None]), torch.from_numpy(points.reshape(t, 136)),
                torch.from_numpy(flows), int(row['label']))
