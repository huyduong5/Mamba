"""Rebuild the 24-page report from the frozen server snapshot; no network or training."""
from pathlib import Path
import json, statistics, hashlib, math
from xml.sax.saxutils import escape
from PIL import Image, ImageDraw
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor, Color, white
from reportlab.platypus import Paragraph, Table, TableStyle
from reportlab.lib.styles import ParagraphStyle
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent; REPO=ROOT.parents[1]; A=ROOT/'assets'; DATA=ROOT/'data'
OUT=REPO/'output/pdf/TinyLight_LUMEN_Report.pdf'
S=json.loads((DATA/'server_snapshot.json').read_text()); F=S['files']
STAMP='02/11/2026, 18:50 (UTC+7)'
NAVY='#092F5D';BLUE='#4D80B9';PALE='#D3DCEB';TEAL='#007F9A';INK='#172C41';GREY='#526375'
for n,f in [('R','DejaVuSans.ttf'),('B','DejaVuSans-Bold.ttf')]:
 pdfmetrics.registerFont(TTFont(n,str(A/'fonts'/f)))
pdfmetrics.registerFontFamily('R',normal='R',bold='B',italic='R',boldItalic='B')
# Embedded logo images and their original alpha masks.
for label,num in [('school',1),('faculty',7)]:
 im=Image.open(A/f'reference-{num:03d}.png').convert('RGBA')
 im.putalpha(Image.open(A/f'reference-{num+1:03d}.png').convert('L'))
 im.save(A/f'{label}.png')
# Deterministic ground-truth illustration; no predictions are invented.
ann=DATA/'scene_annotation.json'
d=json.loads(ann.read_text());image_path=A/'original_scene.png'
im=Image.open(image_path).convert('RGB');obj=d['objects'][0];(x1,y1),(x2,y2)=obj['points']['exterior']
scene=im.copy();dr=ImageDraw.Draw(scene)
for o in d['objects']:
 p,q=o['points']['exterior'];dr.rectangle((*p,*q),outline='#FFDD00',width=2)
scene.save(A/'scene.png');im.crop((max(0,x1-30),max(0,y1-30),min(im.width,x2+30),min(im.height,y2+30))).resize((300,300)).save(A/'crop.png')
(DATA/'illustration.json').write_text(json.dumps({'image':str(image_path.relative_to(REPO)),'annotation':str(ann.relative_to(REPO)), 'selection':'first lexicographic train annotation 100018.png.json; first object crop', 'original_image':'bstld-DatasetNinja/train/img/100018.png', 'original_annotation':'bstld-DatasetNinja/train/ann/100018.png.json','bbox':[x1,y1,x2,y2],'class':obj['classTitle']},indent=2))
# Derive benchmark from individual shared-scorer artifacts, not cached aggregates.
labels={'p6_b0_100ep':'YOLO26n (1280)','p6_winner_100ep':'YOLO26n (1536)','bl_final_yolov8n':'YOLOv8n','bl_final_yolov9t':'YOLOv9t','bl_final_yolov10n':'YOLOv10n','bl_final_yolo11n':'YOLO11n','bl_final_yolo12n':'YOLO12n','bl_final_mamba_t':'Mamba-YOLO-T'}
B=[]
for stage,label in labels.items():
 ds=[];sources=[]
 for path,v in F.items():
  if path.startswith('results/final_test/'+stage+'/') and (path.endswith('metrics_scorer.json') or (stage=='bl_final_mamba_t' and path.endswith('/metrics.json'))):
   assert v['provenance']['scored_by']=='scripts/score_predictions.py'
   ds.append(v);sources.append(path)
 assert len(ds)==3,(stage,len(ds))
 def stat(fn):
  vals=[fn(v['metrics']) for v in ds];return [statistics.mean(vals),statistics.stdev(vals)]
 B.append({'model':label,'n':len(ds),'tiny':stat(lambda m:m['ap_by_bucket_cls']['tiny']),'map50':stat(lambda m:m['map50']),'map95':stat(lambda m:m['map50_95']),'sources':sources})
L=[]
for backend,label in [('baseline','Baseline'),('cnn_control','CNN control'),('mamba2','LUMEN-Mamba')]:
 p=f'experiments/lumen_mamba/results/{backend}_1536_b2_30ep_s0/val_shared/metrics_scorer.json';v=F[p]
 assert F[p.split('/val_shared')[0]+'/status.json']['status']=='SUCCESS'
 L.append({'model':label,'tiny':v['metrics']['ap_by_bucket_cls']['tiny'],'map50':v['metrics']['map50'],'params':v['efficiency']['params_m'],'source':p})
(DATA/'derived.json').write_text(json.dumps({'benchmark':B,'lumen_seed0':L,'snapshot_time':S['captured_at']},indent=2))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13})
fig,ax=plt.subplots(figsize=(9.8,3.0));xs=list(range(3));width=.33
for off,key,col,title in [(-width/2,'tiny',BLUE,'Tiny AP50'),(width/2,'map50',NAVY,'mAP50')]:
 bars=ax.bar([x+off for x in xs],[v[key]*100 for v in L],width,color=col,label=title)
 ax.bar_label(bars,fmt='%.2f',padding=3,fontsize=12)
ax.set_xticks(xs,[v['model'] for v in L]);ax.set_ylim(0,85);ax.set_ylabel('AP (%)');ax.spines[['top','right']].set_visible(False);ax.legend(loc='upper center',ncol=2,frameon=False);fig.tight_layout();fig.savefig(A/'lumen_chart.png',dpi=180);plt.close(fig)

c=canvas.Canvas(str(OUT),pagesize=(960,540));c.setTitle('Phát hiện đèn giao thông nhỏ với YOLO và Mamba');c.setAuthor('Dương Quang Huy - 23001524')
page=0;CHECKS=[]
def rect(x,y,w,h,color=PALE,stroke=None,r=0):
 c.setFillColor(HexColor(color));c.setStrokeColor(HexColor(stroke or color))
 if r:c.roundRect(x,540-y-h,w,h,r,stroke=bool(stroke),fill=1)
 else:c.rect(x,540-y-h,w,h,stroke=bool(stroke),fill=1)
def txt(t,x,y,w=870,size=18,color=INK,bold=False,maxh=None,align=0):
 style=ParagraphStyle('s',fontName='B' if bold else 'R',fontSize=size,leading=size*1.32,textColor=HexColor(color),alignment=align)
 p=Paragraph(t,style);_,h=p.wrap(w,800)
 if maxh is not None:assert h<=maxh+0.1,(page,t,h,maxh)
 assert x>=0 and x+w<=961 and y+h<=541,(page,t,y,h)
 p.drawOn(c,x,540-y-h);CHECKS.append({'page':page,'text':t,'x':x,'y':y,'w':w,'h':h});return h
def img(p,x,y,w,h):c.drawImage(str(p),x,540-y-h,w,h,preserveAspectRatio=True,anchor='c',mask='auto')
def start(title=None):
 global page
 if page:c.showPage()
 page+=1
 if title:
  rect(0,0,960,58,NAVY);txt(title,16,15,865,20,'#FFFFFF')
  img(A/'school.png',911,2,44,52)
  rect(889,507,71,33,NAVY);txt(f'{page-1}/22',891,512,65,17,'#FFFFFF',align=1)
def source(t):txt(t,34,485,835,8.8,GREY,maxh=22)
def callout(t,y=423,color=NAVY):
 rect(34,y,892,49,'#EEF3F8');rect(34,y,4,49,color);txt(t,49,y+9,860,16,color,maxh=37)
def table(headers,rows,widths,x=40,y=110,size=15):
 style=ParagraphStyle('cell',fontName='R',fontSize=size,leading=size*1.25,textColor=HexColor(INK))
 def p(t,b=False):return Paragraph(('<b>'+str(t)+'</b>') if b else str(t),style)
 data=[[p(v,True) for v in headers]]+[[p(v) for v in row] for row in rows]
 tb=Table(data,colWidths=widths,hAlign='LEFT');tb.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),HexColor(BLUE)),('ROWBACKGROUNDS',(0,1),(-1,-1),[HexColor('#D3DCEB'),HexColor('#E9EDF3')]),('GRID',(0,0),(-1,-1),.7,white),('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),9),('RIGHTPADDING',(0,0),(-1,-1),9),('TOPPADDING',(0,0),(-1,-1),9),('BOTTOMPADDING',(0,0),(-1,-1),9)]))
 _,h=tb.wrap(900,500);assert y+h<482,(page,h);tb.drawOn(c,x,540-y-h)
def box(t,x,y,w=150,h=64,color='#E9EDF3',size=16):
 rect(x,y,w,h,color,stroke=BLUE,r=5);txt(t,x+9,y+10,w-18,size,align=1,maxh=h-14)
def arrow(x1,y1,x2,y2,color=NAVY):
 c.setStrokeColor(HexColor(color));c.setLineWidth(1.8);c.line(x1,540-y1,x2,540-y2)
 a=math.atan2(y2-y1,x2-x1)
 for b in [-.5,.5]:c.line(x2,540-y2,x2-8*math.cos(a+b),540-(y2-8*math.sin(a+b)))
sections=['Giới thiệu và tổng quan','Đối tượng nghiên cứu','Lý thuyết và phương pháp','Thực nghiệm','Kết luận và mở rộng']
def agenda(active=None):
 start('Nội dung' if active is None else sections[active-1])
 for i,t in enumerate(sections,1):
  y=140+(i-1)*57;col=NAVY if active is None or i==active else '#B4D7EB'
  c.setFillColor(HexColor(col));c.circle(104,540-y-11,12,fill=1,stroke=0)
  txt(str(i),92,y+1,24,13,'#FFFFFF',align=1);txt(t,145,y,710,21,col,bold=i==active)

start();img(A/'reference-000.png',0,0,960,540);img(A/'faculty.png',43,16,76,78);img(A/'school.png',837,10,76,85)
txt('KHOA TOÁN - CƠ - TIN HỌC',143,35,440,22,'#FFFFFF',True)
txt('TRƯỜNG ĐẠI HỌC<br/>KHOA HỌC TỰ NHIÊN',585,33,245,20,'#FFFFFF',True)
rect(197,176,566,150,NAVY,stroke='#061D35',r=24)
txt('Phát hiện đèn giao thông nhỏ<br/>với YOLO và Mamba',215,206,530,29,'#FFFFFF',True,align=1)
txt('Dương Quang Huy - 23001524',200,365,560,24,'#FFFFFF',align=1)
txt('Báo cáo nghiên cứu | Cập nhật '+STAMP,170,416,620,12,'#FFFFFF',align=1)
for x,y in [(730,490),(780,410),(820,380)]:
 c.setStrokeColor(white);c.setLineWidth(.8);c.line(x,540-y,960,540-(y-(960-x)))
agenda();agenda(1)
start('Đặt vấn đề')
txt('Một đèn nhỏ,<br/>hai yêu cầu đồng thời',35,96,300,26,NAVY,True)
txt('Định vị chính xác vị trí đèn và nhận dạng trạng thái trong cảnh giao thông phức tạp.',35,178,285,19)
txt('• Ít pixel mô tả vật thể<br/>• Sai lệch box nhỏ làm IoU giảm mạnh<br/>• Nền sáng và lớp off gây khó phân biệt',35,280,290,17)
img(A/'scene.png',350,95,575,324);img(A/'crop.png',777,313,135,135)
txt('Khung vàng: ground truth; crop phóng đại',350,431,400,12,GREY)
source('Nguồn: Bosch / DatasetNinja, '+image_path.name+'; chọn ảnh đầu theo thứ tự tên. Đây không phải prediction.')
start('Tổng quan các hướng tiếp cận')
for title,body,x,y in [('CNN / YOLO','Đặc trưng cục bộ, detector hiệu quả.\nBaseline: YOLO26n, v8n, v9t, v10n.',40,102),('Attention','Mở rộng tương tác giữa vùng ảnh.\nYOLO12n là đối chứng thực tế.',500,102),('Mamba / SSM','Selective state-space và scan không gian.\nMamba-YOLO; LocalMamba [1,2].',40,267),('Tăng độ phân giải','Input lớn hoặc chia lát SAHI [5].\nCần báo cả độ chính xác và chi phí.',500,267)]:
 rect(x,y,420,140,'#E9EDF3');txt(title,x+16,y+12,385,21,NAVY,True);txt(body.replace('\n','<br/>'),x+16,y+52,385,16)
source('[1] Mamba-YOLO, arXiv:2406.05835. [2] LocalMamba, arXiv:2403.09338. [5] SAHI, arXiv:2202.06934.')
agenda(2)
start('Bộ dữ liệu nghiên cứu')
table(['Tập dữ liệu','Vai trò','Số ảnh','Ghi chú'],[['Bosch train_tune','Huấn luyện','4.374','5 bag; nhãn 4 lớp'],['Bosch val_seq','Chọn cấu hình','719','2 bag riêng; không trùng bag/MD5'],['Bosch test','Benchmark cuối','8.334','Tách khỏi screening LUMEN'],['LISA / S2TLD','Ngoài miền','Chưa báo cáo','Chưa có kết quả trong bản chụp này']],[230,180,110,360],y=110)
callout('Khóa class ID: 0 = off, 1 = green, 2 = red, 3 = yellow.')
source('Nguồn: Bosch splits/split_report.json; metrics_scorer.json (n_images); docs/LABEL_AUDIT_*.md.')
start('Đặc tả bài toán')
box('Ảnh RGB',42,110,195,75);arrow(237,147,300,147);box('Detector',300,110,270,75);arrow(570,147,630,147);box('Box + class<br/>+ confidence',630,110,285,75)
table(['Nhóm kích thước','Diện tích box A = w × h'],[['Tiny','0 ≤ A &lt; 16² pixel²'],['Small','16² ≤ A &lt; 32² pixel²'],['Medium / Large','32² ≤ A &lt; 96² / A ≥ 96² pixel²']],[300,580],y=230)
callout('Scorer hiện hành chia bucket theo tọa độ ảnh gốc, không theo kích thước input đã resize.')
source('Nguồn kiểm tra code: ap_by_bucket.load_gt() và size_bucket.py trên sol1; khác mô tả resize trong tài liệu cũ.')
agenda(3)
start('Cơ sở lý thuyết')
txt('Ba vai trò được tách riêng trong giả thuyết LUMEN',35,85,890,21,NAVY)
table(['CNN / local','Mamba / context','Reliability gate'],[['Giữ chi tiết không gian','Truyền thông tin theo scan','Học mức phối trộn'],['Đặc trưng của đèn nhỏ và vùng lân cận','Context từ F4, phân giải thấp hơn F3','Kết hợp local, context và độ chênh lệch'],['Đối chứng CNN bắt buộc','Lợi ích SSM phải được kiểm chứng','Không phải uncertainty đã calibration']],[293,293,294],y=145,size=17)
callout('Câu hỏi: context từ Mamba có bổ sung ích lợi vượt quá việc thêm tham số?')
source('[1,2] Mamba-YOLO / LocalMamba; [3] MambaOut, arXiv:2405.07992. Kiến trúc LUMEN là đề xuất của dự án.')
start('Baseline và giao thức so sánh')
table(['Nhóm','Khởi tạo / cấu hình','Cách diễn giải'],[['YOLO26n, v8n, v9t, v10n, 11n, 12n','Pretrained COCO; recipe chọn trên val','Benchmark 100 epoch; 3 seed/model'],['Mamba-YOLO-T','Random init; batch 2, imgsz 1536','Có confound khởi tạo so với YOLO pretrained'],['LUMEN và đối chứng','YOLO26n pretrained; batch 2, imgsz 1536','Screening 30 epoch; seed 0 hoàn tất']],[270,300,310],y=105,size=16)
callout('Không đặt số test 100 epoch và số validation 30 epoch vào cùng một bảng xếp hạng.')
source('Nguồn: final_test/*/metrics_scorer.json; bl_final_mamba_t/*/metrics.json; LUMEN manifest.json.')
start('Những gì đã thử và bài học')
table(['Thử nghiệm / sự cố','Bài học áp dụng'],[['Off-path P2, GMSPPF, NWD / AS-NWD','Không được giữ trong các vòng tuning trước; tránh mặc định ghép thêm module/loss.'],['Gate từng không được lưu trong checkpoint','Kiểm tra optimizer, gradient, state dict và output sau reload.'],['Tiny AP cũ từng dùng sai IoU matching','Tách IoU đánh giá 0,50 với NMS IoU 0,70; dùng chung scorer.'],['So sánh random init với pretrained','Ghi rõ nguồn khởi tạo; không quy toàn bộ chênh lệch cho kiến trúc.']],[355,525],y=110,size=16)
source('Nguồn: docs/RESULTS.md, Decision log 15-29/10/2026; LUMEN docs/VALIDATION.md. Không tái dùng số legacy lỗi.')
start('Kiến trúc LUMEN-Mamba')
box('Ảnh RGB',35,110,130,60);arrow(165,140,210,140);box('YOLO26n<br/>backbone',210,105,170,70)
arrow(380,140,430,140);box('F3 (stride 8)',430,110,170,60)
arrow(515,170,515,210);box('F4 (stride 16)',430,210,170,60);arrow(515,270,515,310);box('F5 / deep path',430,310,170,60)
box('Local correction',680,100,235,60);arrow(600,140,680,130)
box('Axial Mamba + resize',680,210,235,60);arrow(600,240,680,240)
box('Gate + residual → F3′',680,310,235,60);arrow(915,130,942,130);arrow(942,130,942,340);arrow(942,340,915,340);arrow(798,270,798,310);arrow(600,160,638,160);arrow(638,160,638,340);arrow(638,340,680,340)
box('Neck + Detect head',665,405,250,60);arrow(798,370,798,405);arrow(600,340,665,430)
txt('F3 identity đi thẳng vào residual.<br/>Adapter sửa skip F3 dùng bởi neck;<br/>đường F4/F5 backbone giữ nguyên.',35,272,340,18)
source('Nguồn: lumen_mamba/model.py::_predict_once và blocks.py::ContextAdapter. Sơ đồ chức năng, không theo tỷ lệ tensor.')
start('Local-context adapter')
box('F4 → Conv 1×1',35,103,255,60);box('Scan hàng: → và ←',360,80,270,50);box('Scan cột: ↓ và ↑',360,145,270,50);box('Trung bình<br/>hai trục',705,103,215,66);arrow(290,125,360,105);arrow(290,145,360,170);arrow(630,105,705,125);arrow(630,170,705,150)
txt('Reset state mỗi hàng/cột; chia sẻ trọng số mixer. Trung bình hai hướng và hai trục.',40,202,880,14)
rect(40,229,880,153,'#E9EDF3')
txt('L = DWConv(F3)     C = Resize(Proj(AxialMamba(Proj(F4))))',58,245,845,18)
txt('G = sigmoid(Conv1×1([L, C, |L − C|]))',58,287,845,19,NAVY,True)
txt('F3′ = F3 + α · G · C + β · L',58,331,845,21,NAVY,True)
callout('hidden = 64; d_state = 16; expand = 2; headdim = 8; α, β khởi tạo 0,01.')
source('Nguồn: blocks.py. Một block axial không tương đương tương tác toàn cục mọi cặp pixel; gate chưa được calibration.')
start('Hàm loss và cơ chế tối ưu')
rect(35,100,425,285,'#E9EDF3');txt('ĐANG HUẤN LUYỆN',53,118,387,15,TEAL,True)
txt('Native loss của YOLO26',53,153,387,23,NAVY,True)
txt('Giữ criterion và assignment gốc.<br/><br/>Các run LUMEN hiện có:<br/><b>nwd_lambda = 0</b><br/><br/>Không thay kiến trúc và loss cùng lúc khi kiểm chứng.',53,208,387,17)
rect(495,100,425,285,'#E9EDF3');txt('ĐÃ CÀI ĐẶT, CHƯA CÓ KẾT QUẢ',513,118,387,14,TEAL,True)
txt('NWD bổ sung (tùy chọn)',513,153,387,22,NAVY,True)
txt('L_box = L_box,native + λ · L_NWD<br/><br/>d² = Δx² + Δy² + (Δw² + Δh²)/4<br/>NWD = 1 − exp(−d / C)<br/><br/>Positive boxes, đơn vị pixel; C = 12,8.',513,208,387,17)
callout('NWD được gắn vào cả hai nhánh loss; chưa có bằng chứng nó cải thiện LUMEN.')
source('[4] NWD, arXiv:2110.13389. Code: AdditiveNWD/tiny_nwd; implementation có trọng số size/quality và ổn định số.')
agenda(4)
start('Thiết lập thực nghiệm')
table(['Thành phần','Benchmark detector','Screening LUMEN'],[['Dữ liệu đánh giá','Bosch test: 8.334 ảnh','Bosch val_seq: 719 ảnh'],['Epoch / seed','100 / 0,1,2','30 / seed 0; seed 1 đang chạy'],['Input / batch','1280 hoặc 1536; batch theo model','1536 / batch 2; cùng recipe'],['Metric','mAP50, mAP50-95, class-aware tiny AP50','Cùng scorer, không dùng test chọn model'],['Compute','Server sol1, 2 × RTX 4090','GPU chia sẻ; latency không là benchmark độc quyền']],[210,335,335],y=106,size=15)
source('Nguồn: configs, manifests và metric provenance. Conf=0,001; NMS IoU=0,70; chốt dữ liệu '+STAMP+'.')
start('Benchmark các detector trên Bosch test')
fmt=lambda z:f'{z[0]*100:.2f} ± {z[1]*100:.2f}'
table(['Model / input','n','Tiny AP50 (%)','mAP50 (%)','mAP50-95 (%)'],[[r['model'] if 'YOLO26n' in r['model'] else r['model']+(' (1280)' if r['model']=='YOLO11n' else ' (1536)'),'3',fmt(r['tiny']),fmt(r['map50']),fmt(r['map95'])] for r in B],[245,45,195,195,200],y=89,size=13.5)
txt('Mean ± sample std; ba seed. Mamba-YOLO-T hiện đã đủ seed, biến động lớn.',40,446,880,15,NAVY,True)
source('Nguồn: tính lại từ từng metrics_scorer.json; Mamba-T dùng metrics.json với provenance cùng score_predictions.py.')
start('LUMEN và đối chứng: validation, seed 0')
img(A/'lumen_chart.png',55,78,850,250)
table(['Mô hình','Params (M)','Seed 0','Seed 1 tại thời điểm chốt'],[[r['model'],f"{r['params']:.4f}",'Hoàn tất','Chờ lượt' if i==1 else 'Đang chạy'] for i,r in enumerate(L)],[240,150,160,330],y=335,size=13)
source('Nguồn: LUMEN */val_shared/metrics_scorer.json và status.json. n=1: không có error bar hay kết luận ý nghĩa thống kê.')
start('Phân tích kết quả và giới hạn')
delta=(L[2]['tiny']-L[0]['tiny'])*100;dc=(L[1]['tiny']-L[0]['tiny'])*100
rect(35,100,420,145,'#E9EDF3');txt(f'{delta:+.2f} điểm AP',53,120,380,33,NAVY,True);txt('LUMEN so với baseline<br/>Tiny AP50, val, seed 0',53,175,380,18)
rect(495,100,425,145,'#E9EDF3');txt(f'{dc:+.2f} điểm AP',513,120,385,33,NAVY,True);txt('CNN control so với baseline<br/>Chưa đủ seed để xác nhận cải thiện',513,175,385,18)
txt('• Mamba chưa vượt baseline; chưa đạt điều kiện nâng lên 100 epoch.<br/>• Context có ích hay gây nhiễu vẫn là giả thuyết cần ablation.<br/>• GPU chia sẻ: không diễn giải latency thành tốc độ triển khai.<br/>• GFLOPs LUMEN ghi 0 trong export là phép đo không hợp lệ, không phải chi phí bằng 0.',40,284,880,17)
source('Nguồn: LUMEN shared metric, efficiency và kế hoạch promotion. Không dùng prediction minh họa khi chưa audit tương thích.')
agenda(5)
start('Kết luận')
table(['Khía cạnh','Kết luận tại thời điểm báo cáo'],[['Benchmark','YOLO12n có mAP50 cao nhất; YOLOv10n có tiny AP50 cao nhất trong bảng test.'],['Khả năng tái lập','Đã có scorer chung, source snapshot, checkpoint và ba seed cho benchmark detector.'],['LUMEN-Mamba','Đã triển khai và train 30 epoch seed 0. Tiny AP50 thấp hơn baseline trên validation.'],['Giả thuyết khoa học','Chưa chứng minh selective context tốt hơn CNN; cần seed tiếp và kiểm chứng cơ chế.']],[220,660],y=110,size=17)
source('Nguồn: snapshot server '+STAMP+'. Không khẳng định SOTA hoặc lợi ích kiến trúc khi chưa có bằng chứng.')
start('Hướng phát triển và tài liệu tham khảo')
txt('Ưu tiên theo bằng chứng',35,85,890,22,NAVY,True)
txt('1. Hoàn tất seed 1; kiểm tra độ ổn định của kết quả âm tính.<br/>2. Nếu tín hiệu đủ mạnh: matched control và context intervention.<br/>3. Chỉ thử loss / 100 epoch khi qua gate; sau đó đánh giá ngoài miền.',40,130,875,18)
rect(35,253,890,215,'#E9EDF3')
refs=[('[1] Wang et al. Mamba-YOLO (2024).','2406.05835'),('[2] Huang et al. LocalMamba (2024).','2403.09338'),('[3] Yu & Wang. MambaOut (2024 / CVPR 2025).','2405.07992'),('[4] Wang et al. Normalized Gaussian Wasserstein Distance.','2110.13389'),('[5] Akyon et al. SAHI (ICIP 2022).','2202.06934')]
for i,(t,r) in enumerate(refs):txt(t+' <link href="https://arxiv.org/abs/'+r+'" color="'+NAVY+'">arXiv:'+r+'</link>',52,268+i*36,850,13.5)
source('Nguồn dữ liệu nội bộ và hash nằm trong gói mã nguồn báo cáo; đường dẫn paper được nhúng trực tiếp.')
start();rect(0,0,960,387,NAVY);rect(0,387,960,153,'#F1F1F1');txt('Cảm ơn thầy và các bạn<br/>đã lắng nghe!',120,165,740,37,'#FFFFFF')
img(A/'faculty.png',790,315,55,58);img(A/'school.png',860,310,57,65);txt('Dương Quang Huy',120,435,700,20,NAVY,True)
assert page==24;c.save();(ROOT/'qa/layout_checks.json').write_text(json.dumps(CHECKS,ensure_ascii=False,indent=2))
print(OUT)
