"""Render the recorded results into a compact English two-page report."""
from pathlib import Path
from io import BytesIO
import json
from PIL import Image
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.colors import HexColor, white
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph
from reportlab.lib.utils import ImageReader

root=Path(__file__).resolve().parent
m=json.loads((root/"results/metrics.json").read_text())
W,H=A4
c=canvas.Canvas(str(root/"report.pdf"),pagesize=A4)
c.setTitle("CV-082 | Weather recognition from outdoor photos")
ink=HexColor("#1E3442"); green=HexColor("#39796F"); muted=HexColor("#546874")
shade=HexColor("#EBF4F1")
M=40; usable=W-2*M
def p(text,x,y,w,size=10,lead=14):
    q=Paragraph(text,ParagraphStyle("body",fontName="Helvetica",fontSize=size,leading=lead,textColor=ink))
    _,h=q.wrap(w,1000);q.drawOn(c,x,y-h);return y-h
def header(n,title):
    c.setFillColor(green);c.rect(0,H-9,W,9,fill=1,stroke=0)
    c.setFont("Helvetica-Bold",10);c.setFillColor(muted);c.drawString(M,H-39,"COM404  |  CV-082  |  WEATHER RECOGNITION")
    c.drawRightString(W-M,H-39,f"{n} / 2")
    c.setFillColor(ink);c.setFont("Helvetica-Bold",22);c.drawString(M,H-75,title)
    c.setFont("Helvetica",10.5);c.drawString(M,H-95,"Mujtaba Sameer Musa Muhaysin  |  Al-Farabi University")
    c.setStrokeColor(HexColor("#B5C7C5"));c.line(M,H-107,W-M,H-107)
    return H-127
def section(t,b,y,x=M,w=usable):
    c.setFillColor(green);c.setFont("Helvetica-Bold",12);c.drawString(x,y,t)
    return p(b,x,y-9,w)-20
def footer():
    c.setStrokeColor(HexColor("#B5C7C5"));c.line(M,35,W-M,35)
    c.setFont("Helvetica",8);c.setFillColor(muted);c.drawString(M,22,"MWD credited mirror  |  Held-out test set  |  Seed 82")
y=header(1,"Classifying outdoor weather images")
y=section("Problem","Classify four weather categories from still images and compare an SVM using handcrafted image descriptors with a fine-tuned compact CNN. The actual dataset labels are cloudy, rain, shine and sunrise; fog and snow are not included.",y)
y=section("Data and split","Ajayi's MWD (Mendeley Data V1, CC BY 4.0) specifies 1,125 images. The original download was blocked (HTTP 403), so the credited PerceptiLabs 224 x 224 mirror was used: 1,123 images (300 cloudy, 214 rain, 252 shine, 357 sunrise). Resizing to 96 x 96 and removing 26 exact resized duplicates left 1,097 images. A stratified 70/15/15 split (seed 82) produced 767 train, 165 validation and 165 test images.",y)
y=section("Method","SVM: 48 HSV histogram bins, four contrast/gradient statistics and 40 spatial uniform-LBP bins, standardized using training statistics. An RBF SVM selected C = 5 from 1, 5 and 20 using validation accuracy. CNN: ImageNet MobileNetV2, frozen trunk through block_15_add, five warm-up head-training epochs, then fine-tune the last block and convolution with Adam at 0.00015. Keep batch-normalization frozen; restore weights with lowest validation loss. Four-class output uses softmax.",y)
c.setFillColor(green);c.setFont("Helvetica-Bold",12);c.drawString(M,y,"Accuracy on identical 165 test images")
y-=12
for i,(label,right) in enumerate([("Handcrafted SVM",m["svm_accuracy"]),("Fine-tuned CNN",m["cnn_accuracy"])]):
    y-=45
    c.setFillColor(shade);c.roundRect(M,y,usable,39,6,stroke=0,fill=1)
    c.setFont("Helvetica-Bold",12);c.setFillColor(ink);c.drawString(M+12,y+23,label)
    c.setFont("Helvetica",9);c.drawString(M+12,y+10,"157 correct / 165 images")
    c.setFont("Helvetica-Bold",22);c.drawRightString(W-M-12,y+12,f"{100*right:.2f}%")
y-=23
y=section("Comparison","Overall test accuracy is identical, but error types differ. For example, the SVM sends three shine images to cloudy, compared with one for the CNN. All 31 rain test images are correct for the SVM; the CNN sends one rain image to sunrise.",y)
c.setFillColor(green);c.setFont("Helvetica-Bold",12);c.drawString(M,y,"Three held-out examples of classification errors")
y-=10
im=Image.open(root/"results/error_strip.png").convert("RGB")
buf=BytesIO();im.save(buf,format="JPEG",quality=85);buf.seek(0)
h=usable*im.height/im.width
c.drawImage(ImageReader(buf),M,y-h,width=usable,height=h)
y-=h
assert y>40,y
footer();c.showPage()
y=header(2,"Errors and feature importance")
c.drawImage(str(root/"results/confusion_matrices.png"),M,y-214,width=usable,height=214,mask="auto")
y-=230
# Two panels: compact importance graphic and interpretation.
iw=usable*.56; ih=iw*2.7/5
c.drawImage(str(root/"results/feature_importance.png"),M,y-ih,width=iw,height=ih)
x=M+iw+9
c.setFillColor(green);c.setFont("Helvetica-Bold",11);c.drawString(x,y-12,"Feature importance")
bottom=p("Mean accuracy drop over 20 test permutations: colour <b>47.52 pp</b>, LBP <b>29.24 pp</b>, contrast <b>0.76 pp</b>. Colour matters most for this SVM. Error bars show standard deviations.",x,y-20,usable-iw-9,9.2,12)
y=min(y-ih,bottom)-16
c.setFillColor(green);c.setFont("Helvetica-Bold",11);c.drawString(M,y,"Limitations and sources")
y=p("One image-level split, near-duplicates may remain; the processed mirror lacks two original images. No fog/snow classes, location split or road-safety validation. Source: Ajayi (2018), MWD, <link href='https://doi.org/10.17632/4drtyfjtfy.1' color='#39796F'>doi:10.17632/4drtyfjtfy.1</link> (CC BY 4.0); <link href='https://github.com/PerceptiLabs/Weather-Analysis' color='#39796F'>PerceptiLabs mirror</link>; <link href='https://keras.io/api/applications/mobilenet/' color='#39796F'>Keras MobileNetV2</link>, OpenCV and scikit-learn. ChatGPT assisted code, evaluation, plots and report drafting; numerical results are from actual execution.",M,y-9,usable,10.2,14)
assert y>39,y
footer();c.save()
