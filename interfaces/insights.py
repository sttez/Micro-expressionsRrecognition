"""Shared RGB panel. Each row of temporal bars corresponds to a window, not absolute time."""
import cv2
import numpy as np

CN = dict(surprise='惊讶', repression='压抑', happiness='高兴', disgust='厌恶', others='其他')


def render(engine):
    if engine.last_face is None:
        return None, ''
    panel = np.full((210, 480, 3), [18, 27, 42], np.uint8)
    gray = cv2.resize((engine.last_face * 255).astype(np.uint8), (144, 144))
    face = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    panel[5:149, 8:152] = face
    if engine.last_landmarks is not None:
        for x, y in (engine.last_landmarks.reshape(-1, 2) * 143).astype(int):
            cv2.circle(panel, (8+x, 5+y), 1, (78, 255, 199), -1)
    if engine.last_flow is not None:
        speed, angle = cv2.cartToPolar(*engine.last_flow, angleInDegrees=True)
        hsv = np.stack([angle/2, np.full_like(angle, 220), np.minimum(speed*2500, 255)], -1)
        panel[5:149, 168:312] = cv2.resize(cv2.cvtColor(hsv.astype('uint8'), cv2.COLOR_HSV2RGB), (144,144))
    attention = engine.last_attention or {}
    if 'spatial' in attention:
        mask = attention['spatial'][-1]
        if np.ptp(mask) > 1e-7:
            mask = cv2.resize((mask-mask.min())/np.ptp(mask), (144,144))
            rgb = cv2.applyColorMap((mask*255).astype('uint8'), cv2.COLORMAP_JET)[:, :, ::-1]
            panel[5:149, 328:472] = cv2.addWeighted(face, .5, rgb, .5, 0)
    for i, label in enumerate(('Landmarks', 'Flow', 'Spatial')):
        cv2.putText(panel, label, (8+i*160, 164), cv2.FONT_HERSHEY_SIMPLEX, .42, (210,224,242), 1)
    if 'temporal' in attention:
        weights = attention['temporal'].ravel()
        for i, value in enumerate(weights):
            start, end = int(464*i/len(weights)), int(464*(i+1)/len(weights))
            cv2.rectangle(panel, (8+start, 204-int(32*value/max(weights.max(), 1e-8))),
                          (max(8+start, 6+end), 204), (61, 200, 172), -1)
    info = '下方柱状图为时间权重（从早到晚）' if 'temporal' in attention else '暂无时间权重'
    if 'modalities' in attention:
        a, b, c = attention['modalities'].mean(axis=0)
        info += f' · 图像 {a:.0%} / 关键点 {b:.0%} / 光流 {c:.0%}'
    return panel, info
