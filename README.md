# Remas CCTV Analytics

تحليل كاميرات المراقبة داخل الفروع: اكتشاف الأشخاص، تتبّعهم (BoT-SORT + Re-ID)، عدّ الزبائن داخل مناطق محددة (Zone Counting)، وفصل الموظفين عن الزبائن.
مبني على YOLO26 + OpenCV، وجاهز يشتغل على جهازك أو على سيرفر GPU بنفس الكود.

## هيكل المشروع
```
configs/
  botsort_cctv.yaml    إعدادات BoT-SORT مع Re-ID لكاميرا CCTV ثابتة (الافتراضي)
  bytetrack_cctv.yaml  إعدادات ByteTrack بديلة
data/
  raw/                 الفيديوهات الأصلية من الـ NVR (متجاهلة في git)
  processed/           فيديوهات بعد المعالجة (متجاهلة في git)
  output/              النتائج: الفيديو المرسوم + events.csv + occupancy.csv
models/                أوزان YOLO (متجاهلة في git — تتحمّل تلقائيًا)
src/
  config.py            كل الإعدادات والمناطق في مكان واحد (Settings)
  schemas.py           هياكل البيانات (BoundingBox, TrackedPerson, ZoneCountEvent ...)
  video_reader.py      قراءة فيديو أو RTSP (مع إخفاء الباسورد في اللوج)
  video_writer.py      كتابة الفيديو الناتج
  detector.py          تحميل موديل YOLO واكتشاف الأشخاص
  tracker.py           تتبع الأشخاص (BoT-SORT/ByteTrack) ودعم موديل customer/staff
  track_filter.py      تصفية الـ IDs الشبحية القصيرة (TrackConfirmer)
  staff_classifier.py  فصل الموظفين عن الزبائن (staff_zones + كشف الزي الأبيض)
  zones.py             عدّ الزبائن داخل مناطق مضلّعة (العدد اللحظي + Peak)
  counter.py           عدّ الدخول/الخروج بخط افتراضي (معزول حاليًا لمرحلة كاميرا الباب)
  visualizer.py        الرسم على الفريم
  pipeline.py          ربط كل الخطوات ببعض
  main.py              نقطة التشغيل (CLI)
tools/
  pick_points.py       اختيار نقاط المناطق/الخطوط بالماوس من فريم فيديو
  extract_frames.py    استخراج صور تدريب مع pre-labeling تلقائي
tests/                 اختبارات (تشتغل من غير GPU ولا موديل)
```

## التثبيت (من أول clone)
```bash
git clone https://github.com/Moataz-Elzuhery/CCTV-Analysis.git
cd CCTV-Analysis
python -m venv .venv
.venv\Scripts\activate            # ويندوز   |   source .venv/bin/activate  (لينكس)

# 1) ثبّت PyTorch الأول من https://pytorch.org
#    (على سيرفر الـ GPU اختار نسخة CUDA المناسبة)
# 2) بعدين:
pip install -r requirements-dev.txt
copy .env.example .env            # لينكس: cp .env.example .env
```

## التشغيل
حط فيديو تجريبي مصرّح باستخدامه في `data/raw/test.mp4` وبعدين من فولدر المشروع الرئيسي:
```bash
python -m src.main                                           # الإعدادات الافتراضية
python -m src.main --video data/raw/cam1.mp4 --show          # مع نافذة معاينة (q للخروج)
python -m src.main --process-fps 6 --no-video                # سريع للـ 24/7 بدون حفظ MP4
python -m src.main --device cpu                              # إجبار CPU
python -m src.main --video rtsp://user:pass@IP:554/stream1   # بث مباشر
```
`--device auto` (الافتراضي) بيختار GPU لو موجود وإلا CPU، فمفيش تعديل في الكود عند النقل للسيرفر.
أول تشغيل بيحمّل أوزان YOLO تلقائيًا داخل `models/`.

المخرجات في `data/output/`:
* `tracked_video.mp4` (اختياري، يُعطّل بـ `--no-video`)
* `tracked_video.events.csv` (لحظات تغيّر عدد الزبائن في كل منطقة)
* `tracked_video.occupancy.csv` (عدد الزبائن والموظفين كل ثانية)

## الإعدادات والـ `.env`
القيم اللي بتتغير من بيئة لبيئة (أو سرّية) بتتحط في `.env`، مش في الكود:
```bash
cp .env.example .env        # ويندوز: copy .env.example .env
```
بعدين عدّل `.env` (مثلًا `VIDEO_SOURCE=rtsp://user:pass@IP:554/stream1` و`DEVICE=cpu`).
الأولوية: **فلاج الـ CLI ← `.env` ← القيم الافتراضية في `src/config.py`**، والقيمة الفاضية معناها "استخدم الافتراضي".

- `.env` متجاهَل في git (فيه باسوردات الكاميرات). اللي بيترفع `.env.example` بس.
- باسورد رابط الـ RTSP بيتخفّى (`rtsp://***@IP`) في اللوج ورسائل الخطأ.
- المسارات النسبية في `.env` بتتحسب من فولدر المشروع الرئيسي.
- إعدادات الضبط (`zones` / `DEFAULT_CUSTOMER_ZONE`) فضلت في `config.py` عشان مش سرّية.

## ضبط منطقة العدّ (Zone Counting)
في `src/config.py` → `DEFAULT_CUSTOMER_ZONE` بنسب من أبعاد الفيديو (مضلع لمنطقة الزبائن داخل المحل، مستبعد منه الموظفين ورا الكاونتر).
تقدر تختار نقاط أي منطقة جديدة بالماوس عبر `python -m tools.pick_points --video data/raw/test.mp4 --frame 300` وتنسخ النقاط في `config.py`.

## اختبار دقة الاكتشاف (ملف occupancy)
كل تشغيل بيطلّع `tracked_video.occupancy.csv` فيه **عدد الأشخاص داخل كل منطقة كل ثانية** (`time_s`, `customers`, ...)، بالإضافة لملف `tracked_video.events.csv` اللي بيسجل لحظات تغيّر العدد فقط.
الطريقة: اختار 5 لحظات في الفيديو، عدّ الزبائن بنفسك في كل لحظة، وقارنها بالسطر المقابل للثانية دي في الملف.

`MIN_TRACK_SECONDS` (في `.env`، الافتراضي 0.5) = أقل مدة لازم الشخص يتتبّع فيها قبل ما نثق فيه.
إعدادات التتبع موجودة في `configs/bytetrack_cctv.yaml` (`track_buffer: 120` لتقليل تغيّر الـ IDs عند الزحمة).

## اختيار نقاط الخط/المنطقة بالماوس
بدل التخمين، افتح فريم من الفيديو واضغط على النقاط:
```bash
python -m tools.pick_points --video data/raw/test.mp4 --frame 300 --points 2
```
اضغط بالماوس على النقاط، `u` تراجع، `Enter` تخلّص، `Esc` إلغاء. هيطبعلك القيم جاهزة تتحط في `config.py`
(وهنستخدمها لمناطق الكاشير لاحقًا بدون `--points` عشان ترسم مضلع).

## الاختبارات
```bash
python -m pytest
```

## أفكار للمراحل الجاية
`Zone Detection` ثم `Queue Monitoring`: أضف `zones.py` بنفس أسلوب `counter.py`
(كلاس صغير بياخد `list[TrackedPerson]` ويرجّع نتائج)، من غير ما تلمس باقي الكود.
