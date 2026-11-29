const $ = (id) => document.getElementById(id);
const integer = new Intl.NumberFormat('ru-RU');
const decimal = new Intl.NumberFormat('ru-RU', { maximumFractionDigits: 3 });
const seconds = (value) => Number.isFinite(value) ? `${decimal.format(value)} с` : '—';
const count = (value) => Number.isFinite(value) ? integer.format(value) : '—';
const STATUS = {
  waiting: ['Ожидание', 'neutral'], running: ['В работе', 'active'],
  finished: ['Завершён', 'neutral'], interrupted: ['Прерван', 'warn'], hacked: ['Засчитано', 'active'],
};
const CALL_STATUS = {
  queued: ['В очереди', 'neutral'], running: ['Запрос отправлен', 'active'],
  retry: ['Повтор', 'warn'], done: ['Ответ получен', 'neutral'], error: ['Ошибка', 'danger'],
};
const KIND_LABELS = {
  uniqueness: 'Проверка однозначности', 'gen-random': 'Случайный генератор',
  analysis: 'Анализ решения', tests: 'Генерация тестов', review: 'Разбор раунда',
  validator: 'Валидатор входа', checker: 'Чекер выхода',
};
const SCALES = { small: 'малый', intermediate: 'средний', large: 'большой', single: 'одиночный' };
const VERDICTS = { PASSED: 'Прошёл', INVALID: 'Невалидный', UNVERIFIABLE: 'Без проверки', CORRECT_FAILED: 'Ошибка эталона' };
const renderKeys = new Map();
let latest;
let overview;
let selectedPair = pairFromLocation();
let selectedId;
let selectedRound;
let detailKey;
let refreshTimer;
let stateRequest;

function pairFromLocation() {
  return new URLSearchParams(location.search).get('pair') || '';
}

function pairQuery(pair) {
  return pair ? `?${new URLSearchParams({ pair })}` : '';
}

function node(tag, value, className) {
  const element = document.createElement(tag);
  if (value !== undefined && value !== null) element.textContent = value;
  if (className) element.className = className;
  return element;
}

function empty(text, tag = 'p') {
  return node(tag, text, 'empty');
}

function stamp(at) {
  // The LLM journal prints server-local timestamps. Preserve those clock values.
  if (typeof at === 'string') return at.match(/\d{2}:\d{2}:\d{2}/)?.[0] || '—';
  if (!Number.isFinite(at)) return '—';
  return new Date(at * 1000).toLocaleTimeString('ru-RU', { timeZone: 'Europe/Moscow' });
}

function updateBlock(name, data, render) {
  const key = JSON.stringify(data);
  if (renderKeys.get(name) === key) return;
  renderKeys.set(name, key);
  render();
}

function measurements(events) {
  const tests = new Map();
  for (const [index, event] of events.entries()) {
    if (event.event === 'deep_input' || event.event === 'deep_test' || event.event === 'targeted_test') {
      const previous = tests.get(event.sha);
      tests.set(event.sha, { ...previous, ...event, cpu: previous?.cpu_alone ?? event.cpu ?? previous?.cpu,
        reference_cpu: event.reference_cpu ?? previous?.reference_cpu });
    } else if (event.event === 'slow_test' || event.event === 'slow_test_remeasured') {
      const key = event.sha || index;
      const previous = tests.get(key);
      tests.set(key, { ...previous, ...event, cpu_alone: event.cpu,
        reference_cpu: event.reference_cpu ?? previous?.reference_cpu });
    }
  }
  return [...tests.values()];
}

function testName(test) {
  if (test.dimension) return test.dimension;
  if (test.hypothesis) return `H${test.hypothesis}`;
  return test.sha?.slice(0, 7) || 'Тест';
}

function profileLines(profile) {
  if (typeof profile !== 'string') return [];
  const metrics = Object.fromEntries(Array.from(profile.matchAll(/(\w+)=(\d+)/g), ([, key, value]) => [key, Number(value)]));
  if (Number.isFinite(metrics.scanned_elements)) {
    return [
      `Просмотрено ${count(metrics.scanned_elements)} эл.`,
      `Вызовы ${count(metrics.solve_calls)} · раскрытия ${count(metrics.solve_expanded)}`,
      `Отсечения ${count(metrics.solve_pruned)}`,
    ];
  }
  if (Number.isFinite(metrics.visits)) {
    return [
      `${count(metrics.visits)} узлов`,
      `${count(metrics.roots)} запросов · ${count(metrics.zero_mask_double_branches)} развилок`,
      `${count(metrics.early_prunes)} ранних отсечений`,
    ];
  }
  return [];
}

function drawTests(tests, limit) {
  const measured = tests.filter((test) => Number.isFinite(test.cpu));
  const slow = [...measured].sort((a, b) => b.cpu - a.cpu).slice(0, 5);
  const axisMax = Math.max(limit || 0, ...slow.map((test) => Math.max(test.cpu, test.reference_cpu || 0)));
  const chart = $('cpu-chart');
  const legend = node('div', undefined, 'chart-legend');
  legend.append(node('span', 'Исходное решение'), node('span', 'Эталон'));
  if (limit > 0) legend.append(node('span', 'Порог TLE'));
  const axis = node('div', undefined, 'axis mono');
  const midpoint = node('span', seconds(axisMax / 2));
  midpoint.style.left = '50%';
  axis.append(node('span', '0'), midpoint, node('span', seconds(axisMax)));
  if (slow.length && axisMax > 0) {
    chart.setAttribute('aria-hidden', 'true');
    chart.replaceChildren(legend, axis);
    for (const test of slow) {
      const row = node('div', undefined, 'chart-row');
      const track = node('div', undefined, 'track');
      const bar = node('span', undefined, 'bar');
      bar.style.width = `${test.cpu / axisMax * 100}%`;
      track.append(bar);
      if (Number.isFinite(test.reference_cpu)) {
        const ref = node('span', undefined, 'bar ref');
        ref.style.width = `${test.reference_cpu / axisMax * 100}%`;
        track.append(ref);
      }
      if (limit > 0) {
        const threshold = node('span', undefined, 'threshold');
        threshold.style.left = `${limit / axisMax * 100}%`;
        track.append(threshold);
      }
      row.append(node('span', testName(test), 'chart-label mono'), track, node('span', seconds(test.cpu), 'chart-time mono'));
      chart.append(row);
    }
  } else {
    chart.removeAttribute('aria-hidden');
    chart.replaceChildren(empty('Целевые замеры появятся после генерации и проверки тестов.'));
  }
  $('tests-table').hidden = !tests.length;
  const rows = tests.slice(-30).reverse().map((test) => {
    const row = node('tr');
    const label = node('td', testName(test), 'mono');
    const tags = [test.round != null ? `R${test.round}` : '', test.hypothesis ? `H${test.hypothesis}` : '', SCALES[test.scale]].filter(Boolean);
    if (tags.length) label.append(node('small', tags.join(' · ')));
    const [primary, ...details] = profileLines(test.profile);
    const profile = node('td', primary ?? '—', 'mono');
    profile.append(...details.map((line) => node('small', line)));
    row.append(label, node('td', seconds(test.cpu), 'mono'), node('td', seconds(test.reference_cpu), 'mono'),
      node('td', Number.isFinite(test.memory_mb) ? `${decimal.format(test.memory_mb)} МиБ` : '—', 'mono'),
      profile, node('td', test.verdict || VERDICTS[test.status] || test.status || '—'));
    return row;
  });
  $('tests').replaceChildren(...rows);
}

function drawHypotheses(events) {
  const plans = new Map(events.filter((e) => e.event === 'deep_plan').map((e) => [String(e.round), e.hypotheses || []]));
  const rounds = [...plans.keys()];
  if (!plans.has(selectedRound)) selectedRound = rounds.at(-1);
  $('round-picker').hidden = rounds.length < 2;
  updateBlock('round-options', rounds, () => {
    const options = rounds.map((round) => new Option(round, round));
    $('round-select').replaceChildren(...options);
  });
  if (selectedRound !== undefined) $('round-select').value = selectedRound;
  const plan = plans.get(selectedRound) || [];
  updateBlock('hypotheses', plan, () => {
    if (!plan.length) {
      $('hypotheses').replaceChildren(empty('Гипотезы появятся после анализа решения.'));
      return;
    }
    const list = node('ol', undefined, 'hyp-list');
    plan.forEach((hyp, index) => {
      const item = node('li');
      const kind = { time: 'TLE', memory: 'MLE', output: 'WA', crash: 'RE' }[hyp.kind] || hyp.kind || '';
      const mechanism = {
        work_count: 'Объём работы после отсечения', unit_cost: 'Стоимость операции',
        case_distribution: 'Распределение наборов',
      }[hyp.mechanism];
      const claim = node('span', hyp.claim);
      if (mechanism) claim.prepend(node('strong', `${mechanism}. `));
      item.append(node('span', `H${index + 1} ${kind}`, `hyp-chip mono${hyp.kind === 'time' ? ' time' : ''}`), claim);
      list.append(item);
    });
    $('hypotheses').replaceChildren(list);
  });
}

const EVENT_NAMES = {
  asset_pinned: 'Валидатор закреплён', uniqueness: 'Проверка однозначности',
  stress_done: 'Стресс-тестирование завершено', deep_plan: 'Гипотезы сформированы',
  deep_invalid: 'Тест отклонён валидатором', deep_resumed: 'Раунд продолжен',
  tle_refine_step: 'Доработка TLE',
  tle_branch_baseline: 'Первичный замер гипотезы TLE',
  round_review: 'Разбор завершённого раунда', asset_retry: 'Повтор генерации',
  asset_failed: 'Генерация не удалась', llm_error: 'Ошибка Qwen',
  found: 'Контртест найден', problem_done: 'Работа по задаче завершена',
};

function eventDetail(event) {
  if (event.event === 'stress_done') return `${count(event.tests)} тестов · ${count(event.invalid)} невалидных`;
  if (event.event === 'deep_plan') return `Раунд ${event.round} · гипотез: ${event.hypotheses?.length || 0}`;
  if (event.event === 'tle_branch_baseline') {
    return `H${event.hypothesis} · ${Number.isFinite(event.cpu) ? seconds(event.cpu) : 'Нет базового кандидата'}`;
  }
  if (event.event === 'tle_refine_step') {
    const result = event.verdict || event.error || (event.improved ? 'Новый лучший замер' : 'Лучший замер сохранён');
    return [`H${event.hypothesis} · шаг ${event.step}`, Number.isFinite(event.cpu) ? seconds(event.cpu) : '', result,
      event.change, profileLines(event.profile)[0]].filter(Boolean).join(' · ');
  }
  if (event.event === 'found') return [event.wrong, event.verdict, event.strategy].filter(Boolean).join(' · ');
  if (event.corrections?.length) return event.corrections.join('\n');
  return [event.kind, event.error || event.reason].filter(Boolean).join(' · ');
}

function drawEvents(events) {
  const shown = events.filter((event) => EVENT_NAMES[event.event]).slice(-20).reverse();
  updateBlock('events', shown, () => {
    const rows = shown.map((event) => {
      const item = node('li', undefined, `event${event.error ? ' warn' : ''}`);
      const body = node('div');
      body.append(node('strong', EVENT_NAMES[event.event], 'event-name'));
      const detail = eventDetail(event);
      if (detail) body.append(node('span', detail, 'event-detail'));
      item.append(node('time', stamp(event.t), 'mono muted'), body);
      return item;
    });
    $('events').replaceChildren(...(rows.length ? rows : [empty('События прогона ещё не записаны.', 'li')]));
  });
}

function callName(call) {
  return KIND_LABELS[call.kind] || KIND_LABELS[call.kind?.split('-')[0]] || call.kind || 'Запрос';
}

function callMeta(call) {
  return [stamp(call.at), Number.isFinite(call.elapsed) ? seconds(call.elapsed) : '', call.attempts > 1 ? `${call.attempts} попытки` : '',
    call.finish === 'length' ? 'обрезан' : '', call.error?.includes('HTTP 429') ? 'HTTP 429' : ''].filter(Boolean).join(' · ');
}

function drawCalls(calls) {
  if (!calls.some((call) => String(call.id) === selectedId)) selectedId = calls.length ? String(calls.at(-1).id) : undefined;
  updateBlock('calls', [calls, selectedId], () => {
    const focused = $('calls').contains(document.activeElement) ? document.activeElement.dataset.call : null;
    const rows = [...calls].reverse().map((call) => {
      const row = node('li');
      const button = node('button', undefined, 'call-button');
      button.type = 'button';
      button.dataset.call = String(call.id);
      button.setAttribute('aria-pressed', String(String(call.id) === selectedId));
      button.setAttribute('aria-controls', 'call-detail');
      const label = node('span');
      label.append(node('span', callName(call), 'call-label'), node('span', callMeta(call), 'call-meta mono'));
      const [text, style] = CALL_STATUS[call.status] || CALL_STATUS.queued;
      button.append(label, node('span', text, `badge ${style}`));
      row.append(button);
      return row;
    });
    $('calls').replaceChildren(...(rows.length ? rows : [empty('Запросы Qwen ещё не записаны.', 'li')]));
    if (focused !== null) [...$('calls').querySelectorAll('button')].find((button) => button.dataset.call === focused)?.focus({ preventScroll: true });
  });
  drawCallDetail(calls.find((call) => String(call.id) === selectedId));
}

function disclosure(label, content, open = false) {
  const section = node('details');
  section.open = open;
  section.append(node('summary', label), node('pre', content));
  return section;
}

async function drawCallDetail(call) {
  const key = JSON.stringify([selectedPair, call || null]);
  if (detailKey === key) return;
  detailKey = key;
  const panel = $('call-detail');
  if (!call) { panel.replaceChildren(); return; }
  const heading = node('div', undefined, 'detail-head');
  heading.append(node('strong', call.kind || 'Запрос', 'mono'));
  if (Number.isFinite(call.tokens_in) || Number.isFinite(call.tokens_out)) {
    heading.append(node('div', `Токены: ${count(call.tokens_in)} вход · ${count(call.tokens_out)} выход`, 'caption'));
  }
  panel.replaceChildren(heading);
  const isCurrent = () => detailKey === key && panel.contains(heading);
  if (call.error) panel.append(node('div', call.error, 'detail-error'));
  if (call.status !== 'done' && call.status !== 'error') {
    panel.append(empty('Запрос и ответ будут доступны после завершения вызова.'));
    return;
  }
  try {
    const response = await fetch(`/api/calls/${encodeURIComponent(call.id)}`, { cache: 'no-store' });
    if (!response.ok) {
      if (response.status === 404 && isCurrent()) {
        panel.append(empty('Подробный журнал вызова пока недоступен.'));
        detailKey = undefined;
        return;
      }
      throw new Error(`HTTP ${response.status}`);
    }
    const detail = await response.json();
    if (!isCurrent()) return;
    if (detail.reply) panel.append(disclosure('Ответ Qwen', detail.reply, true));
    if (detail.error && detail.error !== call.error) panel.append(disclosure('Ошибка', detail.error));
    if (detail.messages?.length) {
      panel.append(disclosure('Отправленный промпт', detail.messages.map((m) => `[${m.role}]\n${m.content}`).join('\n\n')));
    }
  } catch {
    if (!isCurrent()) return;
    panel.append(empty('Подробный журнал вызова пока недоступен.'));
  }
}

function drawPairLinks(state) {
  const pairs = state.pairs || [];
  const statuses = state.pair_statuses || {};
  const nav = $('pair-links');
  nav.hidden = pairs.length < 2;
  updateBlock('pair-links', [pairs, statuses, state.pair], () => {
    const focusedPair = nav.contains(document.activeElement) ? document.activeElement.dataset.pair : undefined;
    const links = pairs.map((pair) => {
      const link = node('a', undefined, 'pair-link');
      link.dataset.pair = pair;
      link.href = `/${pairQuery(pair)}`;
      if (pair === state.pair) link.setAttribute('aria-current', 'page');
      const [label, style] = STATUS[statuses[pair]] || STATUS.waiting;
      link.append(node('span', pair, 'mono'), node('span', label, `badge ${style}`));
      return link;
    });
    nav.replaceChildren(...links);
    links.find((link) => link.dataset.pair === focusedPair)?.focus({ preventScroll: true });
  });
}

function draw(state, loading = false) {
  const { events = [], calls = [], submissions = [], tle_limit: limit } = state;
  const tests = measurements(events);
  const cpus = tests.map((test) => test.cpu).filter(Number.isFinite);
  const peak = cpus.length ? Math.max(...cpus) : null;
  const stress = events.findLast((event) => event.event === 'stress_done');
  const found = events.findLast((event) => event.event === 'found');
  const submission = submissions.at(-1);
  const problem = state.pair?.replace(/-\d+$/, '');
  const summaryVerdict = state.summary?.summary?.[problem]?.[state.pair];
  const localVerdict = found?.verdict || (summaryVerdict === '-' ? '' : summaryVerdict);
  const limits = calls.filter((call) => call.error?.includes('HTTP 429')).length;
  const active = calls.filter((call) => call.status === 'running' || call.status === 'retry').length;
  const [label, style] = STATUS[state.status] || STATUS.waiting;

  $('run-title').textContent = state.pair ? `Прогон ${state.pair}` : 'Прогон';
  $('run-id').textContent = state.run_id || '';
  $('run-status').textContent = label;
  $('run-status').className = `badge ${style}`;
  $('peak').textContent = seconds(peak);
  $('peak-note').textContent = limit > 0 ? `Порог TLE ${seconds(limit)}${peak !== null ? ` · ${decimal.format(100 * peak / limit)}% порога` : ''}` : 'По целевым замерам';
  $('test-count').textContent = loading ? '—' : count(tests.length);
  $('stress-note').textContent = stress ? `Стресс-тесты: ${count(stress.tests)}` : 'Ожидание стресс-тестов';
  $('call-count').textContent = loading ? '—' : count(calls.length);
  $('call-note').textContent = [active ? `В работе: ${active}` : 'По журналу прогона', limits ? `HTTP 429: ${limits}` : ''].filter(Boolean).join(' · ');
  $('call-note').className = `metric-caption${limits ? ' warn' : ''}`;
  $('result').textContent = submission?.status === 'HACKED' || state.status === 'hacked' ? 'HACKED' :
    submission?.verdict || localVerdict || (loading ? '—' : 'Нет контртеста');
  $('result-note').textContent = submission ? [submission.status, submission.id].filter(Boolean).join(' · ') :
    localVerdict ? 'Локальная проверка' : loading ? 'Загрузка выбранной пары' : 'Посылок пока нет';
  $('limit-note').textContent = `Оригинальная сборка и эталон${limit > 0 ? ` · порог TLE ${seconds(limit)}` : ''}`;
  $('request-meta').textContent = 'Выберите запрос, чтобы открыть ответ и промпт';
  drawPairLinks(state);
  updateBlock('tests', [tests, limit], () => drawTests(tests, limit));
  drawHypotheses(events);
  drawEvents(events);
  drawCalls(calls);
}

async function refresh() {
  stateRequest?.abort();
  const controller = new AbortController();
  stateRequest = controller;
  $('refresh').disabled = true;
  clearTimeout(refreshTimer);
  try {
    const response = await fetch(`/api/state${pairQuery(selectedPair)}`, { cache: 'no-store', signal: controller.signal });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const state = await response.json();
    if (stateRequest !== controller) return;
    latest = state;
    overview = state;
    draw(latest);
    $('connection').className = 'connection online';
    $('connection').textContent = `Обновлено ${stamp(latest.generated_at)}`;
  } catch {
    if (stateRequest === controller) {
      $('connection').className = 'connection offline';
      $('connection').textContent = 'Нет связи с журналом';
    }
  } finally {
    if (stateRequest === controller) {
      stateRequest = undefined;
      $('refresh').disabled = false;
      refreshTimer = setTimeout(refresh, 3000);
    }
  }
}

function switchPair(pair) {
  if (pair === selectedPair) return;
  selectedPair = pair;
  latest = undefined;
  selectedId = undefined;
  selectedRound = undefined;
  detailKey = undefined;
  if (overview) {
    const nextPair = pair || overview.pairs?.[0] || overview.pair;
    draw({ run_id: overview.run_id, pair: nextPair, pairs: overview.pairs,
      pair_statuses: overview.pair_statuses, status: overview.pair_statuses?.[nextPair] }, true);
  }
  $('connection').className = 'connection';
  $('connection').textContent = 'Загрузка выбранной пары';
  refresh();
}

$('refresh').addEventListener('click', refresh);
$('pair-links').addEventListener('click', (event) => {
  const link = event.target.closest('a[data-pair]');
  if (!link || event.button !== 0 || event.ctrlKey || event.metaKey || event.altKey || event.shiftKey) return;
  event.preventDefault();
  if (link.getAttribute('aria-current') === 'page') return;
  history.pushState(null, '', link.href);
  switchPair(link.dataset.pair);
});
window.addEventListener('popstate', () => switchPair(pairFromLocation()));
$('round-select').addEventListener('change', (event) => {
  selectedRound = event.target.value;
  if (latest) drawHypotheses(latest.events || []);
});
$('calls').addEventListener('click', (event) => {
  const button = event.target.closest('button[data-call]');
  if (button && latest) {
    selectedId = button.dataset.call;
    drawCalls(latest.calls || []);
  }
});
refresh();
