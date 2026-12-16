"""Reproduce the report's ten-pair retrieval comparison with course data."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from test import Test
import numpy as np


def main():
    lab = Test()
    model, rows = lab.model, lab.gallery
    with np.load(lab.root / 'demo_data/reference.npz', allow_pickle=False) as ref:
        for key, values in [('image_embeddings', lab.images), ('text_embeddings', lab.texts)]:
            print(key, 'max absolute error', abs(values - ref[key]).max(),
                  'max norm error', abs(np.sqrt((values * values).sum(axis=1)) - 1).max())
    print('scale', np.exp(model.weights['logit_scale']))
    print('loss', model.contrastive_loss(lab.images, lab.texts))
    for field in ('text', 'caption', 'headline'):
        texts = lab.texts if field == 'text' else model.encode_text([r[field] for r in rows])
        matrix = model.similarity(lab.images, texts)
        for name, scores in [('T2I', matrix.T), ('I2T', matrix)]:
            hits, gaps = 0, []
            print(field, name, 'query, first, second, first score, second score, paired score')
            for i, row in enumerate(scores):
                first, second = model.rank(row)[:2]
                hits += int(first == i)
                gaps.append(float(row[i] - row[second if first == i else first]))
                print(i+1, first+1, second+1, *('%.6f' % row[j] for j in (first, second, i)))
            print('Top-1', hits, '/', len(rows), 'mean paired margin %.6f' % (sum(gaps)/len(gaps)))
    print('ice cream', lab.text_to_image('ice cream')[0]['score'])


if __name__ == '__main__':
    main()
