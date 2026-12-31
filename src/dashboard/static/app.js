const branchSel = document.getElementById('branchSelect');
const camSel = document.getElementById('cameraSelect');
const winSel = document.getElementById('windowSelect');
const statusEl = document.getElementById('status');

function escapeHtml(value) {
  return String(value ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

async function fetchJson(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

async function loadBranches() {
  const data = await fetchJson('/api/branches');
  const current = branchSel.value;
  branchSel.innerHTML = '<option value="">كل الفروع</option>';
  for (const b of data.branches) {
    const opt = document.createElement('option');
    opt.value = b; opt.textContent = b;
    branchSel.appendChild(opt);
  }
  if (data.branches.includes(current)) branchSel.value = current;
}

async function loadCameras() {
  const branchQuery = branchSel.value ? `?branch=${encodeURIComponent(branchSel.value)}` : '';
  const data = await fetchJson('/api/cameras' + branchQuery);
  const current = camSel.value;
  camSel.innerHTML = '<option value="">كل الكاميرات</option>';
  for (const cam of data.cameras) {
    const opt = document.createElement('option');
    opt.value = cam; opt.textContent = cam;
    camSel.appendChild(opt);
  }
  if (data.cameras.includes(current)) camSel.value = current;
}

function renderBars(rows) {
  const el = document.getElementById('hourlyChart');
  if (!rows.length) { el.innerHTML = '<div class="empty">لا توجد بيانات بعد</div>'; return; }
  const maxVal = Math.max(...rows.map(r => r.customers_avg || 0), 1);
  el.innerHTML = rows.map(r => {
    const val = r.customers_avg ?? 0;
    const pct = Math.max(4, Math.round((val / maxVal) * 140));
    const hour = (r.hour || '').slice(11, 16) || r.hour;
    return `<div class="bar-col">
      <div class="bar-val">${escapeHtml(val)}</div>
      <div class="bar" style="height:${pct}px" title="الذروة: ${escapeHtml(r.customers_peak ?? '-')}"></div>
      <div class="bar-lbl">${escapeHtml(hour)}</div>
    </div>`;
  }).join('');
}

function renderSummary(rows) {
  const el = document.getElementById('summaryTable');
  if (!rows.length) { el.innerHTML = '<div class="empty">لا توجد بيانات بعد</div>'; return; }
  const trs = rows.map(r => `<tr>
    <td style="direction:ltr">${escapeHtml((r.window_start || '').slice(0, 16).replace('T', ' '))}</td>
    <td>${escapeHtml(r.customers_avg ?? '-')}</td>
    <td>${escapeHtml(r.customers_peak ?? '-')}</td>
    <td style="direction:ltr">${escapeHtml(r.peak_hour ?? '-')}</td>
    <td>${escapeHtml(r.staff_avg ?? '-')}</td>
    <td>${escapeHtml(r.dwell_avg_s != null ? r.dwell_avg_s + 's' : '-')}</td>
    <td>${escapeHtml(r.entries ?? '-')}</td>
  </tr>`).join('');
  el.innerHTML = `<table>
    <thead><tr>
      <th>الفترة</th><th>متوسط الزبائن</th><th>الذروة</th>
      <th>ساعة الذروة</th><th>متوسط الموظفين</th><th>متوسط البقاء</th><th>الداخلين</th>
    </tr></thead>
    <tbody>${trs}</tbody>
  </table>`;
}

function renderIssues(rows) {
  const el = document.getElementById('issuesTable');
  if (!rows.length) { el.innerHTML = '<div class="empty">لا توجد مشكلات مسجّلة</div>'; return; }
  const trs = rows.map(r => {
    const badgeColor = r.severity === 'critical' ? '#ef4444' : '#f59e0b';
    return `<tr>
      <td style="direction:ltr">${escapeHtml((r.started_at || '').slice(0, 19).replace('T', ' '))}</td>
      <td style="direction:ltr">${escapeHtml(r.branch || 'default')} / ${escapeHtml(r.camera)}</td>
      <td><span style="color:${badgeColor};font-weight:600">${escapeHtml(r.severity)}</span></td>
      <td>${escapeHtml(r.department)}</td>
      <td>${escapeHtml(r.issue_type)}</td>
      <td>${escapeHtml(r.duration_s)}s</td>
      <td>${escapeHtml(r.details || '-')}</td>
    </tr>`;
  }).join('');
  el.innerHTML = `<table>
    <thead><tr>
      <th>الوقت</th><th>الفرع / الكاميرا</th><th>الخطورة</th><th>القسم</th><th>النوع</th><th>المدة</th><th>التفاصيل</th>
    </tr></thead>
    <tbody>${trs}</tbody>
  </table>`;
}

async function refresh() {
  try {
    const params = [];
    if (branchSel.value) params.push(`branch=${encodeURIComponent(branchSel.value)}`);
    if (camSel.value) params.push(`camera=${encodeURIComponent(camSel.value)}`);
    const q = params.length ? `?${params.join('&')}` : '';
    const qDays = `?days=2${params.length ? '&' + params.join('&') : ''}`;
    const qs = `?window=${winSel.value}&days=2${params.length ? '&' + params.join('&') : ''}`;
    const [me, live, summary, hourly, issues] = await Promise.all([
      fetchJson('/api/me'),
      fetchJson('/api/live' + q),
      fetchJson('/api/summary/daily' + qs),
      fetchJson('/api/hourly' + qDays),
      fetchJson('/api/issues' + q),
    ]);

    if (live.has_data) {
      document.getElementById('kpiLiveCust').textContent = live.customers;
      document.getElementById('kpiLiveStaff').textContent = live.staff;
      const tsText = (live.timestamp || '').slice(0, 19).replace('T', ' ');
      document.getElementById('kpiLiveTime').textContent = live.cameras_reporting > 1
        ? `${tsText} (${live.cameras_reporting} كاميرات)`
        : tsText;
    }
    const latest = summary.rows[summary.rows.length - 1];
    if (latest) {
      document.getElementById('kpiPeakCust').textContent = latest.customers_peak ?? '-';
      document.getElementById('kpiPeakHour').textContent = latest.peak_hour ? `ساعة الذروة: ${latest.peak_hour}` : '-';
      document.getElementById('kpiAvgStaff').textContent = latest.staff_avg != null ? `المتوسط: ${latest.staff_avg}` : '-';
      document.getElementById('kpiDwellAvg').textContent = latest.dwell_avg_s != null ? `${latest.dwell_avg_s}s` : '-';
      document.getElementById('kpiDwellMax').textContent = latest.dwell_max_s != null ? `الأطول: ${latest.dwell_max_s}s` : '-';
    }
    renderBars(hourly.rows);
    renderSummary(summary.rows);
    renderIssues(issues.issues || []);
    statusEl.textContent = `المستخدم: ${me.username} (${me.department}) | آخر تحديث: ${new Date().toLocaleTimeString('ar-EG')}`;
  } catch (err) {
    statusEl.textContent = 'خطأ في التحديث: ' + err.message;
  }
}

branchSel.addEventListener('change', async () => { camSel.value = ''; await loadCameras(); await refresh(); });
camSel.addEventListener('change', refresh);
winSel.addEventListener('change', refresh);
document.getElementById('refreshBtn').addEventListener('click', async () => { await loadBranches(); await loadCameras(); await refresh(); });
loadBranches().then(loadCameras).then(refresh);
setInterval(refresh, 15000);
