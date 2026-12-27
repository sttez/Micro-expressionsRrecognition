"""Local Gradio interface. Each camera session owns its model and temporal state."""
import argparse
import csv
import os
import shutil
import subprocess
import tempfile
from collections import Counter
from pathlib import Path
from time import monotonic

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
import cv2
import gradio as gr

from core.config import Config
from core.inference import InferenceEngine
from interfaces.insights import CN, render
from preprocessing.prepare import select_frames


def blocked(engine):
    return engine.status_message if not engine.ready or engine.detector.error else None


def analyze(rgb, session=None, static=False):
    if rgb is None:
        return '等待输入', {}, None, None, None
    now = monotonic()
    if session is None:
        engine = InferenceEngine()
    else:
        engine, previous = session
        if now - previous > 2:
            engine.reset()
    state = None if static else (engine, now)
    if blocked(engine):
        return engine.status_message, {}, None, None, state
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if static:
        label, probs, box = engine.predict_image(bgr)
    else:
        label, probs, box = engine.predict_frame(bgr, timestamp=now)
    marked = rgb.copy()
    if box is not None:
        x, y, w, h = box
        cv2.rectangle(marked, (x, y), (x+w, y+h), (20, 225, 170), 2)
    panel, info = render(engine)
    if not label:
        text = '正在收集连续帧' if box else '未检测到可对齐的人脸'
        return text, {}, marked, panel, state
    scores = {CN.get(k,k):float(p) for k,p in zip(engine.labels, probs)}
    prefix = '静态辅助结果，缺少真实运动信息' if static else '滑窗分类'
    return f'{prefix} · {CN.get(label,label)}\n{info}', scores, marked, panel, state


def static_result(rgb):
    return analyze(rgb, static=True)[:4]


def transcode(raw):
    if not shutil.which('ffmpeg'):
        return raw
    target = raw.with_name('analysis.mp4')
    result = subprocess.run(['ffmpeg','-loglevel','error','-nostdin','-i',str(raw),
                             '-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(target)],
                            check=False)
    return target if result.returncode == 0 else raw


def video_result(path):
    if not path:
        return '请上传视频', None, None
    engine = InferenceEngine()
    if blocked(engine):
        return engine.status_message, None, None
    cap = cv2.VideoCapture(str(path))
    writer = None
    votes = Counter()
    directory = Path(tempfile.mkdtemp(prefix='maf_'))
    raw, report = directory/'preview.mp4', directory/'windows.csv'
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not 0 < fps < 10000:
            return '视频无法解码或帧率无效', None, None
        with report.open('w', newline='', encoding='utf-8-sig') as stream:
            table = csv.writer(stream)
            table.writerow(['frame','seconds','label','motion_candidate',*engine.labels])
            index = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if writer is None:
                    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*'mp4v'),
                                             fps, frame.shape[1::-1])
                    if not writer.isOpened():
                        raise RuntimeError('无法创建 MP4 视频')
                label, probs, box = engine.predict_frame(frame, timestamp=index/fps)
                active = engine.motion_detector.active is not None
                if label:
                    votes[label] += 1
                    x, y, w, h = box
                    cv2.rectangle(frame, (x,y), (x+w,y+h), (160,230,30), 2)
                    cv2.putText(frame, f'{label} {max(probs):.1%}', (x,max(20,y-8)),
                                cv2.FONT_HERSHEY_SIMPLEX, .65, (160,230,30), 2)
                table.writerow([index, index/fps, label or '', int(active), *(probs if label else [''] * len(engine.labels))])
                writer.write(frame)
                index += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    if not votes:
        return '没有收集到可分类的连续人脸窗口', None, str(report)
    label, count = votes.most_common(1)[0]
    return (f'滑窗众数为{CN.get(label,label)}，占 {count}/{sum(votes.values())} 个有效窗口。'
            '运动候选仅供定位参考。', str(transcode(raw)), str(report))


def clip_result(path, apex):
    """One prediction per pre-cut event, using the checkpoint sampling policy."""
    if not path:
        return '请上传一个已截取的事件片段', {}, None
    engine = InferenceEngine()
    if blocked(engine):
        return engine.status_message, {}, None
    mode = engine.preprocessing_config.get('sampling', 'uniform')
    cap = cv2.VideoCapture(str(path))
    try:
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if n < 2 or n > 100000:
            return '请使用 2 至 100000 帧的可解码短片', {}, None
        if mode != 'uniform' and (apex is None or not 0 <= apex < n):
            return '该模型需要提供峰值帧编号（从 0 开始）', {}, None
        peak = n//2 if mode == 'uniform' else int(apex)
        ids = select_frames(range(n), 0, peak, n-1, engine.sequence_length, mode)
        position = 0
        for index in range(n):
            ok, frame = cap.read()
            if not ok:
                return '视频解码中断', {}, None
            while position < len(ids) and ids[position] == index:
                label, probs, box = engine.predict_frame(frame)
                if box is None:
                    return f'第 {index} 帧无法对齐，请检查片段', {}, None
                position += 1
            if position == len(ids):
                break
        if label is None:
            return '人脸位置不连续，窗口已重置', {}, None
        panel, message = render(engine)
        scores = {CN.get(k,k): float(v) for k,v in zip(engine.labels, probs)}
        return f'{mode} · {CN.get(label,label)} · {message}', scores, panel
    finally:
        cap.release()


def build_app():
    with gr.Blocks(title='MAF-BiLSTM · 视频分析', analytics_enabled=False) as demo:
        gr.Markdown('# 微表情视频分析\nMAF-BiLSTM · 五类片段分类。模型分数不能用于判断真实心理状态。')
        with gr.Tab('单事件分类'):
            gr.Markdown('上传已截取的起始至结束片段。均匀采样无需标注峰值。')
            clip = gr.Video(label='单个完整事件', sources=['upload'])
            apex = gr.Number(label='峰值帧（从 0 开始，apex / fixed 模式必填）', precision=0, value=-1)
            classify = gr.Button('按训练采样方式分类', variant='primary')
            clip_outputs = [gr.Textbox(label='结果'), gr.Label(label='类别分数'),
                            gr.Image(label='关键点 / 光流 / 注意力')]
            classify.click(clip_result, [clip, apex], clip_outputs)
        with gr.Tab('长视频滑窗'):
            video = gr.Video(label='输入视频', sources=['upload'])
            run = gr.Button('生成标注与窗口记录', variant='primary')
            summary = gr.Textbox(label='分析摘要')
            result = gr.Video(label='标注视频（无音轨）')
            report = gr.File(label='下载 CSV')
            run.click(video_result, video, [summary,result,report])
        for static in (False, True):
            with gr.Tab('静态辅助' if static else '摄像头'):
                with gr.Row():
                    with gr.Column():
                        source = gr.Image(sources=['upload'] if static else ['webcam'],
                                          streaming=not static, type='numpy', label='输入')
                        button = gr.Button('分析图片' if static else '清空窗口')
                    with gr.Column():
                        text = gr.Textbox(label='状态')
                        scores = gr.Label(label='类别分数')
                        marked = gr.Image(label='人脸定位')
                        panel = gr.Image(label='关键点 / 光流 / 空间与时间权重')
                outputs = [text, scores, marked, panel]
                if static:
                    button.click(static_result, source, outputs)
                else:
                    session = gr.State(None)
                    source.stream(analyze, [source, session], outputs+[session])
                    button.click(lambda: ('已重置', {}, None, None, None), None, outputs+[session])
    return demo


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--open', action='store_true')
    config = Config()
    build_app().launch(server_name='127.0.0.1', server_port=config.getint('webapp','port',7860),
                       share=False, inbrowser=parser.parse_args().open)
