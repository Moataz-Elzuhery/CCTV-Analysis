// Dashboard polling & chart rendering constants
const REFRESH_INTERVAL_MS = 15000;
const LOOKBACK_DAYS = 2;
const MAX_BAR_HEIGHT_PX = 140;
const MIN_BAR_HEIGHT_PX = 4;

// Cached DOM controls
const branchSelect = document.getElementById('branchSelect');
const cameraSelect = document.getElementById('cameraSelect');
const windowSelect = document.getElementById('windowSelect');
const refreshButton = document.getElementById('refreshBtn');
const statusBanner = document.getElementById('status');

// Escape untrusted text before inserting into HTML template strings
function escapeHtml(rawValue) {
  return String(rawValue ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

// Fetch a JSON endpoint and throw on non-2xx responses
async function fetchJson(url) {
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`HTTP ${response.status}`);
  }
  return response.json();
}

// Build a URL query string including active branch/camera filters
function buildQueryString(extraParams = {}) {
  const searchParams = new URLSearchParams();
  for (const [paramKey, paramValue] of Object.entries(extraParams)) {
    if (paramValue !== undefined && paramValue !== null && paramValue !== '') {
      searchParams.set(paramKey, String(paramValue));
    }
  }
  if (branchSelect.value) {
    searchParams.set('branch', branchSelect.value);
  }
  if (cameraSelect.value) {
    searchParams.set('camera', cameraSelect.value);
  }
  const serialized = searchParams.toString();
  return serialized ? `?${serialized}` : '';
}

// Replace a <select> menu's options while preserving the current selection if still valid
function populateSelect(selectElement, optionValues, defaultLabel) {
  const previousValue = selectElement.value;
  selectElement.innerHTML = `<option value="">${escapeHtml(defaultLabel)}</option>`;
  for (const optionValue of optionValues) {
    const optionElement = document.createElement('option');
    optionElement.value = optionValue;
    optionElement.textContent = optionValue;
    selectElement.appendChild(optionElement);
  }
  if (optionValues.includes(previousValue)) {
    selectElement.value = previousValue;
  }
}

// Load available branches into the branch filter dropdown
async function loadBranches() {
  const branchesData = await fetchJson('/api/branches');
  populateSelect(branchSelect, branchesData.branches, 'كل الفروع');
}

// Load cameras for the selected branch into the camera filter dropdown
async function loadCameras() {
  const branchQuery = branchSelect.value
    ? `?branch=${encodeURIComponent(branchSelect.value)}`
    : '';
  const camerasData = await fetchJson(`/api/cameras${branchQuery}`);
  populateSelect(cameraSelect, camerasData.cameras, 'كل الكاميرات');
}

// Render the hourly average customer bar chart
function renderHourlyChart(hourlyRows) {
  const chartContainer = document.getElementById('hourlyChart');
  if (!hourlyRows.length) {
    chartContainer.innerHTML = '<div class="empty-state">لا توجد بيانات بعد</div>';
    return;
  }

  const maxAverage = Math.max(...hourlyRows.map(hourRow => hourRow.customers_avg || 0), 1);
  chartContainer.innerHTML = hourlyRows.map(hourRow => {
    const averageCustomers = hourRow.customers_avg ?? 0;
    const barHeightPx = Math.max(
      MIN_BAR_HEIGHT_PX,
      Math.round((averageCustomers / maxAverage) * MAX_BAR_HEIGHT_PX),
    );
    const hourLabel = (hourRow.hour || '').slice(11, 16) || hourRow.hour;

    return `<div class="bar-column">
      <div class="bar-value">${escapeHtml(averageCustomers)}</div>
      <div class="bar" style="height:${barHeightPx}px" title="الذروة: ${escapeHtml(hourRow.customers_peak ?? '-')}"></div>
      <div class="bar-label">${escapeHtml(hourLabel)}</div>
    </div>`;
  }).join('');
}

// Render the daily/shift summary table
function renderSummaryTable(summaryRows) {
  const tableContainer = document.getElementById('summaryTable');
  if (!summaryRows.length) {
    tableContainer.innerHTML = '<div class="empty-state">لا توجد بيانات بعد</div>';
    return;
  }

  const tableRowsHtml = summaryRows.map(periodRow => {
    const periodStart = (periodRow.window_start || '').slice(0, 16).replace('T', ' ');
    const averageDwellText = periodRow.dwell_avg_s != null ? `${periodRow.dwell_avg_s}s` : '-';

    return `<tr>
      <td class="ltr-cell">${escapeHtml(periodStart)}</td>
      <td>${escapeHtml(periodRow.customers_avg ?? '-')}</td>
      <td>${escapeHtml(periodRow.customers_peak ?? '-')}</td>
      <td class="ltr-cell">${escapeHtml(periodRow.peak_hour ?? '-')}</td>
      <td>${escapeHtml(periodRow.staff_avg ?? '-')}</td>
      <td>${escapeHtml(averageDwellText)}</td>
      <td>${escapeHtml(periodRow.entries ?? '-')}</td>
    </tr>`;
  }).join('');

  tableContainer.innerHTML = `<table>
    <thead>
      <tr>
        <th>الفترة</th>
        <th>متوسط الزبائن</th>
        <th>الذروة</th>
        <th>ساعة الذروة</th>
        <th>متوسط الموظفين</th>
        <th>متوسط البقاء</th>
        <th>الداخلين</th>
      </tr>
    </thead>
    <tbody>${tableRowsHtml}</tbody>
  </table>`;
}

// Render the operational & food-safety issues table
function renderIssuesTable(issueRows) {
  const tableContainer = document.getElementById('issuesTable');
  if (!issueRows.length) {
    tableContainer.innerHTML = '<div class="empty-state">لا توجد مشكلات مسجّلة</div>';
    return;
  }

  const tableRowsHtml = issueRows.map(issueRow => {
    const severityClass = issueRow.severity === 'critical'
      ? 'severity-badge--critical'
      : 'severity-badge--warning';
    const startedAtText = (issueRow.started_at || '').slice(0, 19).replace('T', ' ');
    const branchLabel = issueRow.branch || 'default';

    return `<tr>
      <td class="ltr-cell">${escapeHtml(startedAtText)}</td>
      <td class="ltr-cell">${escapeHtml(branchLabel)} / ${escapeHtml(issueRow.camera)}</td>
      <td><span class="severity-badge ${severityClass}">${escapeHtml(issueRow.severity)}</span></td>
      <td>${escapeHtml(issueRow.department)}</td>
      <td>${escapeHtml(issueRow.issue_type)}</td>
      <td>${escapeHtml(issueRow.duration_s)}s</td>
      <td>${escapeHtml(issueRow.details || '-')}</td>
    </tr>`;
  }).join('');

  tableContainer.innerHTML = `<table>
    <thead>
      <tr>
        <th>الوقت</th>
        <th>الفرع / الكاميرا</th>
        <th>الخطورة</th>
        <th>القسم</th>
        <th>النوع</th>
        <th>المدة</th>
        <th>التفاصيل</th>
      </tr>
    </thead>
    <tbody>${tableRowsHtml}</tbody>
  </table>`;
}

// Update live customer and staff KPI cards
function updateLiveKpis(liveData) {
  if (!liveData.has_data) {
    return;
  }
  document.getElementById('kpiLiveCust').textContent = liveData.customers;
  document.getElementById('kpiLiveStaff').textContent = liveData.staff;
  const formattedTimestamp = (liveData.timestamp || '').slice(0, 19).replace('T', ' ');
  document.getElementById('kpiLiveTime').textContent = liveData.cameras_reporting > 1
    ? `${formattedTimestamp} (${liveData.cameras_reporting} كاميرات)`
    : formattedTimestamp;
}

// Update peak, average staff, and dwell-time KPI cards from the latest period
function updateSummaryKpis(summaryRows) {
  const latestPeriod = summaryRows[summaryRows.length - 1];
  if (!latestPeriod) {
    return;
  }
  document.getElementById('kpiPeakCust').textContent = latestPeriod.customers_peak ?? '-';
  document.getElementById('kpiPeakHour').textContent = latestPeriod.peak_hour
    ? `ساعة الذروة: ${latestPeriod.peak_hour}`
    : '-';
  document.getElementById('kpiAvgStaff').textContent = latestPeriod.staff_avg != null
    ? `المتوسط: ${latestPeriod.staff_avg}`
    : '-';
  document.getElementById('kpiDwellAvg').textContent = latestPeriod.dwell_avg_s != null
    ? `${latestPeriod.dwell_avg_s}s`
    : '-';
  document.getElementById('kpiDwellMax').textContent = latestPeriod.dwell_max_s != null
    ? `الأطول: ${latestPeriod.dwell_max_s}s`
    : '-';
}

// Fetch all dashboard datasets in parallel and update the UI
async function refreshDashboard() {
  try {
    const filterQuery = buildQueryString();
    const hourlyQuery = buildQueryString({ days: LOOKBACK_DAYS });
    const summaryQuery = buildQueryString({
      window: windowSelect.value,
      days: LOOKBACK_DAYS,
    });

    const [currentUser, liveData, summaryData, hourlyData, issuesData] = await Promise.all([
      fetchJson('/api/me'),
      fetchJson(`/api/live${filterQuery}`),
      fetchJson(`/api/summary/daily${summaryQuery}`),
      fetchJson(`/api/hourly${hourlyQuery}`),
      fetchJson(`/api/issues${filterQuery}`),
    ]);

    updateLiveKpis(liveData);
    updateSummaryKpis(summaryData.rows);
    renderHourlyChart(hourlyData.rows);
    renderSummaryTable(summaryData.rows);
    renderIssuesTable(issuesData.issues || []);

    const lastUpdatedTime = new Date().toLocaleTimeString('ar-EG');
    statusBanner.textContent = `المستخدم: ${currentUser.username} (${currentUser.department}) | آخر تحديث: ${lastUpdatedTime}`;
  } catch (error) {
    statusBanner.textContent = `خطأ في التحديث: ${error.message}`;
  }
}

// Bind filter controls and start periodic auto-refresh
branchSelect.addEventListener('change', async () => {
  cameraSelect.value = '';
  await loadCameras();
  await refreshDashboard();
});

cameraSelect.addEventListener('change', refreshDashboard);
windowSelect.addEventListener('change', refreshDashboard);

refreshButton.addEventListener('click', async () => {
  await loadBranches();
  await loadCameras();
  await refreshDashboard();
});

loadBranches().then(loadCameras).then(refreshDashboard);
setInterval(refreshDashboard, REFRESH_INTERVAL_MS);
