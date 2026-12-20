# Remas CCTV Analytics

نظام تحليل كاميرات المراقبة داخل الفروع (شغّال 24/7): اكتشاف الأشخاص (**YOLO26**)، تتبّع ثابت (**BoT-SORT + Re-ID**)، عدّ الزبائن داخل مناطق محددة (**Zone Counting**)، وفصل الموظفين عن الزبائن بمصنّف خفيف مع التصويت على الـ track (**YOLO-cls**).

---

## 1) التثبيت من أول `clone`
```powershell
git clone https://github.com/Moataz-Elzuhery/CCTV-Analysis.git
cd CCTV-Analysis

python -m venv .venv
.\.venv\Scripts\Activate.ps1      # ويندوز PowerShell  |  لينكس: source .venv/bin/activate

# 1) ثبّت PyTorch أولًا من https://pytorch.org (اختار CUDA على سيرفر الـ GPU)
# 2) ثبّت باقي المكتبات:
pip install -r requirements.txt

# 3) انسخ ملف الإعدادات:
copy .env.example .env            # لينكس: cp .env.example .env
```

---

## 2) الإعدادات الموصى بها في `.env`
الأولوية: **فلاج الـ CLI ← متغيرات البيئة ← `.env` ← الافتراضي في `src/config.py`**.
*(ملف `.env` متجاهل في git عشان باسوردات الكاميرات متترفعش أبدًا.)*

```env
VIDEO_SOURCE=data/raw/test.mp4          # أو رابط RTSP بتاع الكاميرا
MODEL_PATH=models/yolo26m.pt            # yolo26s.pt أسرع للـ CPU | yolo26m.pt أدق للـ GPU
STAFF_CLASSIFIER_PATH=models/staff_cls.pt
IMAGE_SIZE=960
CONFIDENCE=0.30
IOU=0.5
PROCESS_FPS=6                           # 6 فريم/ثانية = أسرع 4-5x وممتاز للـ 24/7
MIN_TRACK_SECONDS=0.5
```

---

## 3) أوامر التشغيل اليومية

### أ) تشغيل على فيديو مسجّل (معاينة أو بدون حفظ فيديو)
```powershell
# معاينة مباشرة على الشاشة (اضغط q للخروج)
python -m src.main --video data/raw/test.mp4 --show

# سريع بدون حفظ فيديو MP4 (يطلع CSV فقط)
python -m src.main --video data/raw/test.mp4 --output data/output/clip1.mp4 --no-video
```

### ب) الربط بكاميرات المحل (NVR / RTSP) والتشغيل 24/7
1. **هات رابط الـ RTSP من جهاز الـ NVR** (يفضّل عمل يوزر View-only بدل `admin`):
   * **Hikvision:** `rtsp://USER:PASS@NVR_IP:554/Streaming/Channels/401` (`401` كاميرا 4 عالية، `402` خفيفة)
   * **Dahua:** `rtsp://USER:PASS@NVR_IP:554/cam/realmonitor?channel=4&subtype=0` (`subtype=0` عالية، `1` خفيفة)
2. **اختبر الرابط في VLC أولًا:** `Media` ← `Open Network Stream` ← حط الرابط واتأكد إن الصورة شغالة.
3. **حط الرابط في `.env`** تحت `VIDEO_SOURCE=...`.
4. **جرّب دقيقتين معاينة للتأكد من حدود المناطق:**
   ```powershell
   python -m src.main --show --no-video
   ```
5. **شغّله 24/7 في وضع السيرفر (بدون نوافذ، بذاكرة محدودة، بكتابة لحظية للـ CSV، وإعادة اتصال تلقائي لو البث فصل):**
   ```powershell
   python -m src.main --headless
   ```

### المخرجات:
* `data/output/tracked_video.occupancy.csv` ← عدد الـ `customers` والـ `staff` كل ثانية (بيتكتب لحظيًا مع `flush`).
* `data/output/tracked_video.events.csv` ← لحظات تغيّر العدد في كل منطقة.
* `data/output/logs/remas.log` ← سجل التشغيل بتدوير تلقائي (حد أقصى ~60 MB، وباسورد الـ RTSP مخفي تلقائيًا `rtsp://***@IP`).

---

## 4) ضبط مناطق العدّ بالماوس (`pick_points`)
لو ركّبت كاميرا جديدة أو عايز تعدّل حدود `DEFAULT_CUSTOMER_ZONE` أو `DEFAULT_STAFF_ZONES` في `src/config.py`:
```powershell
python -m tools.pick_points --video data/raw/test.mp4 --frame 300
```
* اضغط بالماوس على نقاط المضلع، `u` تراجع، `Enter` للإنهاء، `Esc` للإلغاء.
* انسخ النقاط المطبوعة في `src/config.py`.

---

## 5) قياس الدقة (المرحلة 1 — `tools.evaluate`)
قبل وبعد أي تعديل في الموديل أو الإعدادات، قيس الدقة بالأرقام بدل التخمين:

```powershell
# 1) إنشاء ملف عدّ يدوي فارغ كل 5 ثواني + لقطات صور سهلة للعدّ:
python -m tools.evaluate template --video data/raw/test.mp4 --every 5 --out data/eval/clip1_gt.csv --snapshots

# 2) بعد ما تملأ الأرقام اليدوية في clip1_gt.csv وتشغّل النظام على نفس الفيديو:
python -m tools.evaluate compare --gt data/eval/clip1_gt.csv --pred data/output/clip1.occupancy.csv

# لمقارنة أكتر من مقطع مع بعض:
python -m tools.evaluate compare --gt data/eval/clip1_gt.csv data/eval/clip2_gt.csv --pred data/output/clip1.occupancy.csv data/output/clip2.occupancy.csv
```
*(يتجاهل أول ثانيتين تسخين تلقائيًا `--skip-warmup 2.0`؛ لو عايز تشمل `t=0.0s` أضف `--skip-warmup 0`.)*

---

## 6) تدريب أو تحديث مصنّف الموظفين/الزبائن (المرحلة 3)
لو ظهر موظف جديد بزي مختلف أو عايز ترفع دقة `models/staff_cls.pt` على مقاطع جديدة:

```powershell
# 1) قص صور الأشخاص تلقائيًا في data/crops/staff/ و data/crops/customer/
python -m tools.extract_crops --video data/raw/new_clip.mp4 --out data/crops

# 2) افتح الفولدرين في الويندوز واسحب أي صورة غلط للفولدر الصح بالماوس

# 3) درّب المصنّف (يقسّم الداتا حسب الشخص track_id ويحفظ الأوزان في models/staff_cls.pt)
python -m tools.train_staff_classifier --data data/crops --out models/staff_cls.pt
```
*(تأكد إن `STAFF_CLASSIFIER_PATH=models/staff_cls.pt` موجودة في `.env`.)*

---

## 7) الاختبارات (تشتغل بدون GPU ولا موديل)
```powershell
python -m pytest
```

---

## 8) هيكل المشروع
```text
configs/
  botsort_cctv.yaml          BoT-SORT + Re-ID لكاميرا CCTV ثابتة (الافتراضي)
  bytetrack_cctv.yaml        ByteTrack بديل
src/
  config.py                  الإعدادات المركزية والمناطق (Settings)
  schemas.py                 هياكل البيانات (BoundingBox, TrackedPerson, ZoneCountEvent ...)
  video_reader.py            قراءة فيديو أو RTSP مع إعادة اتصال تلقائي وإخفاء الباسورد
  video_writer.py            كتابة الفيديو المرسوم
  csv_sinks.py               كتابة لحظية للـ CSV مع flush فوري للـ 24/7
  logging_setup.py           تدوير تلقائي لملفات اللوج (RotatingFileHandler)
  detector.py                تحميل أوزان YOLO
  tracker.py                 تتبع الأشخاص (BoT-SORT / ByteTrack)
  track_filter.py            تصفية الـ IDs الشبحية القصيرة (TrackConfirmer)
  staff_classifier.py        تصنيف موظف/زبون (ModelStaffClassifier بتصويت track + fallback ألوان)
  zones.py                   عدّ الزبائن داخل مناطق مضلّعة (لحظي + Peak)
  counter.py                 عدّ الدخول/الخروج بخط افتراضي (معزول حاليًا لمرحلة كاميرا الباب)
  visualizer.py              الرسم على الفريم
  pipeline.py                مسار التشغيل الكامل
  main.py                    نقطة التشغيل (CLI + --headless + SIGTERM/Ctrl+C)
tools/
  pick_points.py             اختيار نقاط المناطق بالماوس
  evaluate.py                توليد قوالب العدّ اليدوي وحساب MAE / Bias / Within ±1
  extract_crops.py           قص صور الأشخاص للفرز والتدريب
  train_staff_classifier.py  تدريب مصنّف staff/customer بتقسيم حسب الشخص
  extract_frames.py          استخراج فريمات كاملة مع pre-labeling اختياري
tests/                       اختبارات شاملة (56+ اختبار)
```

---

## 9) خارطة الطريق (Roadmap)
- [x] **المرحلة 0:** تجميد وتنظيف ورفع على GitHub
- [x] **المرحلة 1:** أداة قياس الدقة (`tools/evaluate.py`) والـ Baseline
- [x] **المرحلة 3:** مصنّف صور الأشخاص المقصوصة (`staff_cls.pt`) + التصويت على الـ track
- [x] **المرحلة 4:** جاهزية 24/7 (RTSP reconnect، كتابة CSV لحظية، ذاكرة محدودة، لوج دوّار، `--headless`)
- [ ] **المرحلة 5:** مقاييس الأعمال (الطابور عند الكاشير، مدة الانتظار، أوقات الذروة، وكاميرا الباب)
- [ ] **المرحلة 6:** Backend (`PostgreSQL` + `FastAPI` + `Dashboard`)
- [ ] **المرحلة 7:** النشر والتشغيل (`Docker + GPU`، مراقبة وتنبيهات، وإعادة التدريب)
