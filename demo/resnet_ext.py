# Loaded by Demo_PODS_ViTB16_Gradio.ipynb (Colab): adds the ResNet50 branch and the comparison UI.
# It relies on globals defined in that notebook. The ResNet50 branch loads an earlier
# cosine-similarity checkpoint, not the one reported in the report.
import json, random
import numpy as np, torch, gradio as gr
from torch import nn
from torchvision.models import resnet50
import matplotlib.pyplot as plt

RN_CKPT = '/content/drive/MyDrive/CS231/03_Train_Model/personalized_resnet50_runs/resnet50_shared_masked_anchor_neg2_v3/best.pt'
CASE_DIR = Path('/content/drive/MyDrive/CS231/demo_vit_cases/case_studies'); CASE_DIR.mkdir(parents=True, exist_ok=True)
RN_THR = 0.5

class ResEmb(nn.Module):
    def __init__(self, act='relu'):
        super().__init__()
        self.backbone = resnet50(weights=None); self.backbone.fc = nn.Identity()
        self.head = nn.Sequential(nn.Linear(2048, 512), nn.ReLU() if act == 'relu' else nn.GELU(), nn.Linear(512, 2048))
    def forward(self, x):
        h = self.backbone(x)
        return nn.functional.normalize((h + self.head(h)).float(), dim=1, eps=1e-6)

def load_rn(act='relu'):
    m = ResEmb(act).to(DEVICE)
    r = m.load_state_dict(torch.load(RN_CKPT, map_location='cpu', weights_only=False)['model'], strict=False)
    print('ResNet', act, '| missing:', r.missing_keys[:4], '| unexpected:', r.unexpected_keys[:4])
    return m.eval()

rnet = load_rn('relu')

def _boxes(scene):
    r = detector.predict(scene, imgsz=YOLO_SIZE, conf=YOLO_SCORE, iou=YOLO_NMS_IOU, max_det=YOLO_MAX_DET,
                         agnostic_nms=True, device=0 if DEVICE.type == 'cuda' else 'cpu', verbose=False)[0]
    bs = [clip_box(b, *scene.size) for b in r.boxes.xyxy.cpu().tolist()]
    return [b for b in bs if b[2] > b[0] and b[3] > b[1]]

@torch.inference_mode()
def detect_rn(scene, ref, threshold=None, batch=16):
    thr = RN_THR if threshold is None else threshold
    boxes = _boxes(scene)
    if not boxes: return []
    rf = rnet(tensorize(ref)[None].to(DEVICE)); out = []
    for i in range(0, len(boxes), batch):
        g = boxes[i:i + batch]
        f = rnet(torch.stack([tensorize(scene.crop(b)) for b in g]).to(DEVICE))
        out += [dict(bbox=b, score=float(s)) for b, s in zip(g, (f @ rf.T).flatten().tolist())]
    keep = nms(torch.tensor([o['bbox'] for o in out], dtype=torch.float32), torch.tensor([o['score'] for o in out]), POST_MATCH_NMS_IOU).tolist()
    return [o for o in (out[k] for k in keep) if o['score'] >= thr]

def iou(a, b):
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0])); ih = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = iw * ih
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0

ALL = [json.loads(l) for l in open(ROOT / 'pods_test_dense_external.jsonl', encoding='utf-8')]

def load_case(row):
    rel = Path(row['scene_image_workspace']); sp = PODS_ROOT.joinpath(*rel.parts[rel.parts.index('test_dense'):])
    return Image.open(sp).convert('RGB'), Image.open(ROOT / row['reference_image_dataset']).convert('RGB')

def stat(preds, gt, t):
    p = [x for x in preds if x['score'] >= t]
    return any(iou(x['bbox'], gt) >= .5 for x in p), sum(iou(x['bbox'], gt) < .5 for x in p), p

def pick_act(cases):
    global rnet
    best = None
    for act in ('relu', 'gelu'):
        rnet = load_rn(act); m = []
        for c in cases[:10]:
            p = detect_rn(c['scene'], c['ref'], -1.0)
            pos = [x['score'] for x in p if iou(x['bbox'], c['gt']) >= .5]; neg = [x['score'] for x in p if iou(x['bbox'], c['gt']) < .5]
            if pos: m.append(max(pos) - (max(neg) if neg else 0))
        s = float(np.mean(m)) if m else -9
        print('ResNet head act', act, '| margin dung-sai', round(s, 3))
        if best is None or s > best[0]: best = (s, act)
    rnet = load_rn(best[1]); return best[1]

def run_cases(conds=('in_distribution', 'pose', 'distractors', 'pose_and_distractors'), n=6, seed=7, show=4):
    global RN_THR
    cases = []
    for cond in conds:
        pool = [r for r in ALL if r['condition'] == cond]
        for row in random.Random(seed).sample(pool, min(n, len(pool))):
            sc, rf = load_case(row)
            cases.append(dict(cond=cond, row=row, scene=sc, ref=rf, gt=row['gt_bbox_xyxy'], vit=detect(sc, rf, PAIR_SCORE)))
    for c in cases: c['rn'] = detect_rn(c['scene'], c['ref'], -1.0)
    grid = [i / 20 for i in range(2, 19)]
    RN_THR = max(grid, key=lambda t: np.mean([(lambda h, f, p: h - .25 * f)(*stat(c['rn'], c['gt'], t)) for c in cases]))
    print('Nguong ResNet tu chon (cosine):', RN_THR, '| nguong ViT:', PAIR_SCORE)
    print('%-22s %-9s %-14s %-14s' % ('condition', 'so ca', 'ViT hit/box', 'ResNet hit/box'))
    for cond in conds:
        cs = [c for c in cases if c['cond'] == cond]
        if not cs: continue
        v = [stat(c['vit'], c['gt'], PAIR_SCORE) for c in cs]; r = [stat(c['rn'], c['gt'], RN_THR) for c in cs]
        print('%-22s %-9d %d/%d (%.1f box)   %d/%d (%.1f box)' % (cond, len(cs), sum(x[0] for x in v), len(cs), np.mean([len(x[2]) for x in v]), sum(x[0] for x in r), len(cs), np.mean([len(x[2]) for x in r])))
    for cond in conds:
        cs = [c for c in cases if c['cond'] == cond]
        cs.sort(key=lambda c: -(stat(c['vit'], c['gt'], PAIR_SCORE)[0] != stat(c['rn'], c['gt'], RN_THR)[0]))
        cs = cs[:show]
        if not cs: continue
        fig, ax = plt.subplots(len(cs), 3, figsize=(15, 4.2 * len(cs)), squeeze=False)
        for a, c in zip(ax, cs):
            hv, _, pv = stat(c['vit'], c['gt'], PAIR_SCORE); hr, _, pr = stat(c['rn'], c['gt'], RN_THR)
            a[0].imshow(c['ref']); a[0].set_title(c['row']['target_id'])
            a[1].imshow(draw(c['scene'], pv, [c['gt']])); a[1].set_title('ViT-B/16: %s (%d box)' % ('DUNG' if hv else 'SAI', len(pv)))
            a[2].imshow(draw(c['scene'], pr, [c['gt']])); a[2].set_title('ResNet50: %s (%d box)' % ('DUNG' if hr else 'SAI', len(pr)))
            for x in a: x.axis('off')
        fig.suptitle('Case study: ' + cond + '  (xanh = dap an, do = du doan)'); fig.tight_layout()
        fig.savefig(CASE_DIR / (cond + '.png'), dpi=90); plt.show(); plt.close(fig)
    print('Da luu anh vao', CASE_DIR)
    return cases

def run2(ref, scene, model, thr_v, thr_r, rm_bg):
    if ref is None or scene is None: return None, None, 'Cần cả ảnh tham chiếu và ảnh cảnh', None
    ref = ref.convert('RGB'); scene = scene.convert('RGB')
    ref2 = remove_bg(ref) if rm_bg else ref
    res = {}
    if model in ('ViT-B/16', 'So sánh cả hai'): res['ViT'] = detect(scene, ref2, thr_v)
    if model in ('ResNet50', 'So sánh cả hai'): res['ResNet50'] = detect_rn(scene, ref2, thr_r)
    txt = chr(10).join('[%s] ' % k + (' | '.join('%.3f %s' % (p['score'], p['bbox']) for p in v) or 'không tìm thấy') for k, v in res.items())
    return (draw(scene, res['ViT']) if 'ViT' in res else None), (draw(scene, res['ResNet50']) if 'ResNet50' in res else None), txt, ref2

def launch_demo():
    try: demo.close()
    except Exception: pass
    H = 260
    with gr.Blocks(title='Personalized Object Detection') as d2:
        gr.Markdown('### Personalized Object Detection · so sánh ViT-B/16 và ResNet50')
        with gr.Row():
            ref = gr.Image(type='pil', label='Ảnh tham chiếu', height=H)
            ref_out = gr.Image(label='Ref sau bỏ nền', height=H, interactive=False)
            scene = gr.Image(type='pil', label='Ảnh cảnh', height=H)
        with gr.Row():
            out_v = gr.Image(label='ViT-B/16 (đỏ = dự đoán)', height=H, interactive=False)
            out_r = gr.Image(label='ResNet50 (đỏ = dự đoán)', height=H, interactive=False)
        with gr.Row():
            model = gr.Dropdown(['ViT-B/16', 'ResNet50', 'So sánh cả hai'], value='So sánh cả hai', label='Model', scale=2)
            thr_v = gr.Slider(0.05, 0.95, PAIR_SCORE, step=0.05, label='Ngưỡng ViT', scale=3)
            thr_r = gr.Slider(-0.2, 1.0, RN_THR, step=0.01, label='Ngưỡng ResNet', scale=3)
            rm_bg = gr.Checkbox(True, label='Bỏ nền ref (SAM)', scale=1)
            btn = gr.Button('Chạy', variant='primary', scale=1)
        txt = gr.Textbox(label='Chi tiết', lines=3)
        model.change(lambda m: (gr.update(visible=m != 'ResNet50'), gr.update(visible=m != 'ViT-B/16')), model, [out_v, out_r])
        btn.click(run2, [ref, scene, model, thr_v, thr_r, rm_bg], [out_v, out_r, txt, ref_out])
    d2.launch(share=True, debug=False)
    return d2
