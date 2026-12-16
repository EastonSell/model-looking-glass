/* HF Research Bridge, LoRA Adapter Manager, Dataset Prompt Picker & Side-by-Side Compare View.
 *
 * Talks exclusively to the local loopback API (/api/hf/*, /api/adapters/*, /api/compare*)
 * via bridge.api (which attaches X-MLG-Token). Never renders untrusted HTML or exposes secrets.
 */
(function (global) {
  'use strict';

  /* One-hue sequential blue ramp matching app_lens.js Paper theme. */
  const RAMP = ['#cde2fb', '#b7d3f6', '#9ec5f4', '#86b6ef', '#6da7ec', '#5598e7', '#3987e5',
    '#2a78d6', '#256abf', '#1c5cab', '#184f95', '#104281', '#0d366b'];
  const DETAIL_LIMIT = 256;
  const DATASET_LIMIT = 15;

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function cell(tr, text, className) {
    const td = el('td', className, text ?? '—');
    tr.append(td);
    return td;
  }

  function fmtNum(v, digits = 4) {
    if (typeof v !== 'number' || !Number.isFinite(v)) return '—';
    if (Object.is(v, -0) || v === 0) return '0';
    const abs = Math.abs(v);
    if (abs >= 1000 || (abs > 0 && abs < 1e-4)) return v.toExponential(2);
    return Number(v.toPrecision(digits)).toString();
  }

  function fmtSigned(v, digits = 4) {
    if (typeof v !== 'number' || !Number.isFinite(v)) return '—';
    const s = fmtNum(v, digits);
    return v > 0 ? '+' + s : s;
  }

  function fmtPct(prob, signed = false) {
    if (typeof prob !== 'number' || !Number.isFinite(prob)) return '—';
    const pp = prob * 100;
    if (Math.abs(pp) < 0.005 && pp !== 0) return (signed && pp > 0 ? '+' : pp < 0 ? '-' : '') + '<0.01%';
    const txt = pp.toFixed(2) + '%';
    return signed && pp > 0 ? '+' + txt : txt;
  }

  function fmtBytes(value) {
    const n = Number(value);
    if (!Number.isFinite(n) || n < 0) return '—';
    if (n < 1024) return `${n} B`;
    if (n < 1048576) return `${(n / 1024).toFixed(1)} KiB`;
    if (n < 1073741824) return `${(n / 1048576).toFixed(1)} MiB`;
    return `${(n / 1073741824).toFixed(2)} GiB`;
  }

  function visibleToken(text) {
    if (typeof text !== 'string') return '(unavailable)';
    if (text === '') return '(empty)';
    const shown = text.replace(/\n/g, '⏎').replace(/\t/g, '⇥').replace(/\r/g, '↵');
    if (shown.trim() === '') return '␣'.repeat(Math.min(shown.length, 4));
    const lead = shown.startsWith(' ') ? '·' : '';
    const trail = shown.endsWith(' ') ? '·' : '';
    return lead + shown.trim() + trail;
  }

  function rampColor(magnitude) {
    const clamped = Math.min(1, Math.max(0, Number.isFinite(magnitude) ? magnitude : 0));
    return RAMP[Math.round(clamped * (RAMP.length - 1))];
  }

  function luminance(hex) {
    const channel = (offset) => {
      const value = parseInt(hex.slice(offset, offset + 2), 16) / 255;
      return value <= 0.03928 ? value / 12.92 : Math.pow((value + 0.055) / 1.055, 2.4);
    };
    return 0.2126 * channel(1) + 0.7152 * channel(3) + 0.0722 * channel(5);
  }

  function inkOn(hex) {
    const fill = luminance(hex);
    return (fill + 0.05) / 0.05 >= 1.05 / (fill + 0.05) ? '#000000' : '#ffffff';
  }

  function create(bridge) {
    const $ = (id) => document.getElementById(id);

    const state = {
      busy: false,
      active: false,
      presetsLoaded: false,
      presetsPending: false,
      presets: { vault_token_configured: false, models: [], adapters: [], datasets: [] },
      hfTab: 'models',
      fetchPending: false,
      fetchedPaths: new Map(), // key "repo|subfolder" -> fetch response
      lastFetch: null,
      adaptersState: { base_loaded: false, base_family: null, base_path: null, active_adapter_id: null, active_scale: 1.0, adapters: [] },
      adaptersPending: false,
      datasetPending: false,
      datasetRequest: 0,
      datasetOffset: 0,
      datasetTotal: 0,
      datasetItems: [],
      selectedDatasetItem: null,
      compareResult: null,
      selectedLayer: null,
      selectedSite: null,
      selectedPosition: 0,
      metric: 'l2_diff',
      vizMode: 'heatmap',
      propSite: 'block',
      shiftAxis: 'prob',
      interventionLedger: [],
      detailOffset: 0,
      detailTotal: 0,
      detailRequest: 0,
      detailPending: false,
      obsTab: 'diff',
      modelDepth: null,
      recipes: { a: [], b: [] },
    };
    let distillApi = null;

    function parseRankSlice(raw, label = 'rank_slice') {
      const text = String(raw || '').trim();
      if (!text) return null;
      const cleaned = text.replace(/^\[|\]$/g, '').trim();
      const parts = cleaned.split(/[:,\s]+/).filter(Boolean);
      if (parts.length !== 2 || !/^\d+$/.test(parts[0]) || !/^\d+$/.test(parts[1])) {
        throw new Error(`${label}: use start:end (two non-negative integers, e.g. 0:1 or 1:16).`);
      }
      const start = Number(parts[0]);
      const end = Number(parts[1]);
      if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || start < 0 || end <= start) {
        throw new Error(`${label}: end must be strictly greater than start (e.g. 0:1).`);
      }
      return [start, end];
    }

    function setObsTab(tab) {
      const valid = ['diff', 'lens', 'sweep', 'spectral', 'triad', 'superposition', 'batch'];
      const next = valid.includes(tab) ? tab : 'diff';
      state.obsTab = next;
      for (const name of valid) {
        $(`obs-tab-${name}`)?.setAttribute('aria-selected', String(name === next));
        const panel = $(`obs-panel-${name}`);
        if (panel) panel.hidden = name !== next;
      }
      distillApi?.onTabActivated?.(next);
    }

    function presetKey(repoId, subfolder) {
      return `${repoId || ''}|${subfolder || ''}`;
    }

    function setBanner(id, message, isError = false) {
      const node = $(id);
      if (!node) return;
      node.textContent = message || '';
      node.classList.toggle('error', !!isError);
      node.hidden = !message;
    }

    function syncDisabled() {
      const blocked = state.busy;
      const setDis = (id, dis) => { const n = $(id); if (n) n.disabled = !!dis; };

      setDis('hf-refresh-presets', state.presetsPending);
      setDis('hf-custom-fetch-btn', state.fetchPending);
      setDis('adapter-refresh-btn', blocked || state.adaptersPending);
      setDis('adapter-load-btn', blocked || state.adaptersPending || !state.adaptersState.base_loaded);
      setDis('adapter-deactivate-btn', blocked || state.adaptersPending || !state.adaptersState.active_adapter_id);
      setDis('hf-dataset-load-btn', state.datasetPending);
      setDis('hf-dataset-prev', state.datasetPending || state.datasetOffset <= 0);
      setDis('hf-dataset-next', state.datasetPending || state.datasetOffset + DATASET_LIMIT >= state.datasetTotal);

      setDis('compare-run-btn', blocked);
      setDis('compare-swap-btn', blocked);
      setDis('compare-export-btn', blocked || !state.compareResult);
      setDis('compare-intervention-run', blocked || !state.compareResult);
      setDis('compare-detail-prev', state.detailPending || state.detailOffset <= 0 || !state.compareResult);
      setDis('compare-detail-next', state.detailPending || !state.compareResult || state.detailOffset + DETAIL_LIMIT >= state.detailTotal);

      document.querySelectorAll('#hf-preset-list button[data-action]').forEach((btn) => {
        if (btn.dataset.unsupported === 'true') { btn.disabled = true; return; }
        if (btn.dataset.action === 'fetch') {
          btn.disabled = state.fetchPending;
        } else if (btn.dataset.action === 'load-adapter') {
          btn.disabled = blocked || state.fetchPending || state.adaptersPending || !state.adaptersState.base_loaded;
        } else {
          btn.disabled = blocked || state.fetchPending || state.adaptersPending;
        }
      });
      document.querySelectorAll('#adapter-list button').forEach((btn) => {
        btn.disabled = blocked || state.adaptersPending;
      });
      document.querySelectorAll('#compare-recipes button').forEach((btn) => {
        btn.disabled = blocked;
      });
    }

    /* ====================================================================
       1. HF Research Presets & Custom Fetch
       ==================================================================== */

    async function refreshPresets() {
      if (state.presetsPending) return;
      state.presetsPending = true;
      setBanner('hf-presets-status', 'Loading Hugging Face research presets…');
      syncDisabled();
      try {
        const data = await bridge.api('hf/presets');
        state.presets = {
          vault_token_configured: !!data?.vault_token_configured,
          models: Array.isArray(data?.models) ? data.models : [],
          adapters: Array.isArray(data?.adapters) ? data.adapters : [],
          datasets: Array.isArray(data?.datasets) ? data.datasets : [],
        };
        state.presetsLoaded = true;
        setBanner('hf-presets-status', '');
        renderVaultPill();
        renderPresetList();
        populateDatasetPresetDropdown();
      } catch (error) {
        setBanner('hf-presets-status', `HF presets unavailable: ${error.message || error}`, true);
      } finally {
        state.presetsPending = false;
        syncDisabled();
      }
    }

    function renderVaultPill() {
      const pill = $('hf-vault-pill');
      if (!pill) return;
      const ok = !!state.presets.vault_token_configured;
      pill.textContent = ok ? 'Vault HF_TOKEN: configured' : 'Vault HF_TOKEN: not configured';
      pill.className = `mlg-pill ${ok ? 'ok' : 'warn'}`;
      pill.title = ok
        ? 'HF_TOKEN is resolved server-side from AgentHub Vault or environment; never exposed to the browser.'
        : 'Public Hugging Face repos only. Configure HF_TOKEN in AgentHub Vault for gated/private repos.';
    }

    function renderPresetList() {
      const list = $('hf-preset-list');
      if (!list) return;
      list.replaceChildren();
      const tab = state.hfTab;
      const items = tab === 'models' ? state.presets.models : tab === 'adapters' ? state.presets.adapters : state.presets.datasets;

      if (!items.length) {
        list.append(el('p', 'hint', state.presetsLoaded ? `No ${tab} presets reported by the server.` : 'Open or click Refresh to load presets.'));
        return;
      }

      for (const item of items) {
        if (!item || typeof item !== 'object') continue;
        const repoId = item.repo_id || item.id || '';
        const subfolder = item.subfolder || '';
        const unsupported = item.supported === false;
        const fetched = state.fetchedPaths.get(presetKey(repoId, subfolder)) || (item.local_path ? { path: item.local_path, kind: item.kind } : null);

        const card = el('div', 'hf-card');
        const head = el('div', 'hf-card-head');
        head.append(el('span', 'hf-card-title', item.label || item.title || repoId));
        if (unsupported) {
          const badge = el('span', 'mlg-pill warn', 'Unsupported');
          badge.title = item.reason || item.unsupported_reason || 'Target architecture is not supported in this build.';
          head.append(badge);
        } else if (fetched?.path) {
          head.append(el('span', 'mlg-pill ok', 'Fetched'));
        } else if (item.family) {
          head.append(el('span', 'mlg-pill', item.family));
        }

        const repoLine = el('div', 'hf-card-repo', subfolder ? `${repoId} / ${subfolder}` : repoId);
        card.append(head, repoLine);

        const metaParts = [];
        if (item.base_model || item.base_model_name_or_path) metaParts.push(`base: ${item.base_model || item.base_model_name_or_path}`);
        if (item.description || item.notes) metaParts.push(item.description || item.notes);
        if (unsupported && (item.reason || item.unsupported_reason)) metaParts.push(`Note: ${item.reason || item.unsupported_reason}`);
        if (metaParts.length) card.append(el('p', 'hint', metaParts.join(' · ')));

        const actions = el('div', 'hf-card-actions');
        if (tab === 'models') {
          const fetchBtn = el('button', 'secondary', fetched?.path ? 'Re-fetch' : 'Fetch');
          fetchBtn.type = 'button';
          fetchBtn.dataset.action = 'fetch';
          fetchBtn.dataset.unsupported = String(unsupported);
          fetchBtn.addEventListener('click', () => runHfFetch({ repo_id: repoId, repo_type: item.repo_type || 'model', subfolder: subfolder || undefined, revision: item.revision || undefined }));
          actions.append(fetchBtn);

          if (fetched?.path) {
            const useBtn = el('button', '', 'Use as Checkpoint');
            useBtn.type = 'button';
            useBtn.dataset.action = 'use';
            useBtn.dataset.unsupported = String(unsupported);
            useBtn.addEventListener('click', () => bridge.useCheckpointPath(fetched.path));
            actions.append(useBtn);
          }
        } else if (tab === 'adapters') {
          const fetchBtn = el('button', 'secondary', fetched?.path ? 'Re-fetch' : 'Fetch');
          fetchBtn.type = 'button';
          fetchBtn.dataset.action = 'fetch';
          fetchBtn.dataset.unsupported = String(unsupported);
          fetchBtn.addEventListener('click', () => runHfFetch({ repo_id: repoId, repo_type: item.repo_type || 'model', subfolder: subfolder || undefined, revision: item.revision || undefined }));
          actions.append(fetchBtn);

          const loadBtn = el('button', '', 'Load LoRA');
          loadBtn.type = 'button';
          loadBtn.dataset.action = 'load-adapter';
          loadBtn.dataset.unsupported = String(unsupported);
          loadBtn.title = state.adaptersState.base_loaded ? 'Load this LoRA adapter onto the currently loaded base model' : 'Load a compatible base model first';
          loadBtn.addEventListener('click', async () => {
            let pathOrRepo = fetched?.path || repoId;
            let useSubfolder = fetched?.path ? undefined : (subfolder || undefined);
            if (!fetched?.path) {
              const res = await runHfFetch({ repo_id: repoId, repo_type: item.repo_type || 'model', subfolder: subfolder || undefined, revision: item.revision || undefined });
              if (!res?.path) return;
              pathOrRepo = res.path;
              useSubfolder = undefined;
            }
            await loadAdapter({ path_or_repo: pathOrRepo, subfolder: useSubfolder, label: item.label || repoId, scale: 1.0 });
          });
          actions.append(loadBtn);
        } else {
          const browseBtn = el('button', 'secondary', 'Browse Prompts');
          browseBtn.type = 'button';
          browseBtn.dataset.action = 'browse-dataset';
          browseBtn.addEventListener('click', () => openDatasetPreset(item));
          actions.append(browseBtn);
        }

        card.append(actions);
        list.append(card);
      }
      syncDisabled();
    }

    async function runHfFetch(payload) {
      if (state.fetchPending) return null;
      const repoId = String(payload.repo_id || '').trim();
      if (!repoId) {
        setBanner('hf-fetch-status', 'Enter a Hugging Face repository ID (e.g. EastonS/qwen3-1.7b-conlang).', true);
        return null;
      }
      const body = { repo_id: repoId };
      if (payload.repo_type) body.repo_type = payload.repo_type;
      if (payload.subfolder && String(payload.subfolder).trim()) body.subfolder = String(payload.subfolder).trim();
      if (payload.revision && String(payload.revision).trim()) body.revision = String(payload.revision).trim();

      state.fetchPending = true;
      setBanner('hf-fetch-status', `Fetching ${repoId}${body.subfolder ? ' / ' + body.subfolder : ''} from Hugging Face…`);
      syncDisabled();
      try {
        const res = await bridge.api('hf/fetch', body);
        state.lastFetch = res;
        state.fetchedPaths.set(presetKey(res.repo_id || repoId, res.subfolder || body.subfolder || ''), res);
        setBanner('hf-fetch-status', '');
        renderFetchResult(res);
        renderPresetList();
        if (res.kind === 'checkpoint' && res.path) addCheckpointSuggestion(res.path, res.repo_id || res.path);
        return res;
      } catch (error) {
        setBanner('hf-fetch-status', `Fetch failed: ${error.message || error}`, true);
        return null;
      } finally {
        state.fetchPending = false;
        syncDisabled();
      }
    }

    function addCheckpointSuggestion(path, label) {
      const list = $('model-choices');
      if (!list || !path) return;
      if (Array.from(list.options).some((opt) => opt.value === path)) return;
      const option = document.createElement('option');
      option.value = path;
      option.label = label || path;
      list.append(option);
    }

    function renderFetchResult(res) {
      const box = $('hf-fetch-result');
      if (!box) return;
      box.replaceChildren();
      if (!res) { box.hidden = true; return; }
      box.hidden = false;

      const lines = [
        `Kind: ${res.kind || 'unknown'} · Files: ${res.files_count ?? '—'}`,
        `Path: ${res.path || '—'}`,
      ];
      if (res.family) lines.push(`Family: ${res.family}`);
      if (res.base_model_name_or_path) lines.push(`Base model: ${res.base_model_name_or_path}`);
      box.append(el('div', '', lines.join('\n')));

      const row = el('div', 'hf-card-actions');
      if (res.kind === 'checkpoint' && res.path) {
        const btn = el('button', '', 'Use as Checkpoint');
        btn.type = 'button';
        btn.addEventListener('click', () => bridge.useCheckpointPath(res.path));
        row.append(btn);
      } else if (res.kind === 'lora_adapter' && res.path) {
        const btn = el('button', '', 'Load as LoRA Adapter');
        btn.type = 'button';
        btn.addEventListener('click', () => loadAdapter({
          path_or_repo: res.path,
          label: res.subfolder ? `${res.repo_id}/${res.subfolder}` : (res.repo_id || 'HF Adapter'),
          scale: 1.0,
        }));
        row.append(btn);
      } else if (res.kind === 'dataset') {
        const btn = el('button', 'secondary', 'Open in Dataset Picker');
        btn.type = 'button';
        btn.addEventListener('click', () => openDatasetPreset({ repo_id: res.repo_id }));
        row.append(btn);
      }
      if (row.children.length) box.append(row);
    }

    /* ====================================================================
       2. LoRA Adapters Manager
       ==================================================================== */

    async function refreshAdapters() {
      if (state.adaptersPending) return;
      state.adaptersPending = true;
      syncDisabled();
      try {
        const data = await bridge.api('adapters');
        applyAdapterState(data);
        setBanner('adapters-status', '');
      } catch (error) {
        if (error.httpStatus === 404) {
          setBanner('adapters-status', 'Adapter API routes are not enabled on this server yet.');
        } else {
          setBanner('adapters-status', `Adapter status unavailable: ${error.message || error}`, true);
        }
      } finally {
        state.adaptersPending = false;
        syncDisabled();
      }
    }

    function applyAdapterState(data) {
      if (!data || typeof data !== 'object') return;
      state.adaptersState = {
        base_loaded: !!data.base_loaded,
        base_family: data.base_family || null,
        base_path: data.base_path || null,
        active_adapter_id: data.active_adapter_id ?? null,
        active_scale: typeof data.active_scale === 'number' ? data.active_scale : 1.0,
        adapters: Array.isArray(data.adapters) ? data.adapters : [],
      };
      renderAdapters();
      syncConditionAdapterSelects();
      updateTopbarAdapterBadge();
      distillApi?.onAdaptersChanged?.();
    }

    function updateTopbarAdapterBadge() {
      const badge = $('adapter-badge');
      if (!badge) return;
      const st = state.adaptersState;
      if (!st.adapters.length) {
        badge.hidden = true;
        badge.textContent = '';
        badge.classList.remove('active');
        return;
      }
      const active = st.adapters.find((a) => a.adapter_id === st.active_adapter_id || a.active);
      badge.hidden = false;
      if (active) {
        const scale = typeof active.scale === 'number' ? active.scale : st.active_scale;
        badge.textContent = `LoRA: ${active.label || active.adapter_id} ×${fmtNum(scale, 3)}`;
        badge.classList.add('active');
        badge.title = `Active LoRA adapter: ${active.adapter_id} (rank ${active.rank ?? '?'}, alpha ${active.alpha ?? '?'})`;
      } else {
        badge.textContent = `${st.adapters.length} LoRA loaded · Base active`;
        badge.classList.remove('active');
        badge.title = 'LoRA adapters are loaded in memory; currently running base model.';
      }
    }

    function renderAdapters() {
      const st = state.adaptersState;
      const summary = $('adapters-base-status');
      if (summary) {
        summary.textContent = st.base_loaded
          ? `Base model: ${st.base_family || 'loaded'}${st.active_adapter_id ? ` · Active LoRA: ${st.active_adapter_id} (×${fmtNum(st.active_scale, 3)})` : ' · Base active (no LoRA hooks applied)'}`
          : 'Load a base model (Qwen2/3/2.5-VL, Llama, or GPT-2) before loading LoRA adapters.';
      }
      const list = $('adapter-list');
      if (!list) return;
      list.replaceChildren();

      if (!st.adapters.length) {
        list.append(el('p', 'hint', 'No LoRA adapters loaded. Fetch a preset above or enter a local path / HF repo ID below.'));
        syncDisabled();
        return;
      }

      for (const adapter of st.adapters) {
        const isActive = adapter.active === true || adapter.adapter_id === st.active_adapter_id;
        const card = el('div', `adapter-card${isActive ? ' is-active' : ''}`);
        const head = el('div', 'adapter-card-head');
        head.append(el('span', 'adapter-card-title', adapter.label || adapter.adapter_id));
        head.append(el('span', `mlg-pill ${isActive ? 'accent' : ''}`, isActive ? `Active ×${fmtNum(adapter.scale ?? st.active_scale, 3)}` : 'Standby'));

        const metaLines = [`id: ${adapter.adapter_id} · r=${adapter.rank ?? '?'} · α=${adapter.alpha ?? '?'}`];
        if (Array.isArray(adapter.target_modules) && adapter.target_modules.length) {
          metaLines.push(`targets: ${adapter.target_modules.join(', ')}`);
        }
        const memParts = [];
        if (Number.isFinite(adapter.param_bytes)) memParts.push(`params ${fmtBytes(adapter.param_bytes)}`);
        if (Number.isFinite(adapter.vram_bytes)) memParts.push(`VRAM ${fmtBytes(adapter.vram_bytes)}`);
        if (memParts.length) metaLines.push(memParts.join(' · '));
        if (adapter.repo_id) metaLines.push(`repo: ${adapter.repo_id}${adapter.subfolder ? '/' + adapter.subfolder : ''}`);

        const meta = el('div', 'adapter-card-meta', metaLines.join('\n'));
        const actions = el('div', 'adapter-card-actions');

        const scaleWrap = el('label', 'adapter-scale-inline', 'Scale');
        const scaleInput = document.createElement('input');
        scaleInput.type = 'number';
        scaleInput.min = '-4';
        scaleInput.max = '4';
        scaleInput.step = '0.1';
        scaleInput.value = String(typeof adapter.scale === 'number' ? adapter.scale : 1.0);
        scaleInput.setAttribute('aria-label', `Scale for ${adapter.label || adapter.adapter_id}`);
        scaleWrap.append(scaleInput);

        const activateBtn = el('button', isActive ? 'secondary' : '', isActive ? 'Apply scale' : 'Activate');
        activateBtn.type = 'button';
        activateBtn.addEventListener('click', () => {
          const val = Number(scaleInput.value);
          if (!Number.isFinite(val)) {
            setBanner('adapters-status', 'Adapter scale must be a finite number.', true);
            return;
          }
          activateAdapter(adapter.adapter_id, val);
        });

        const unloadBtn = el('button', 'quiet', 'Unload');
        unloadBtn.type = 'button';
        unloadBtn.addEventListener('click', () => unloadAdapter(adapter.adapter_id));

        actions.append(scaleWrap, activateBtn, unloadBtn);
        card.append(head, meta, actions);
        list.append(card);
      }
      syncDisabled();
    }

    async function loadAdapter(payload) {
      const pathOrRepo = String(payload.path_or_repo || '').trim();
      if (!pathOrRepo) {
        setBanner('adapters-status', 'Enter a local adapter folder or Hugging Face repo ID.', true);
        return;
      }
      const scale = Number(payload.scale ?? 1.0);
      if (!Number.isFinite(scale)) {
        setBanner('adapters-status', 'Scale must be a finite number.', true);
        return;
      }
      const body = { path_or_repo: pathOrRepo, scale };
      if (payload.subfolder && String(payload.subfolder).trim()) body.subfolder = String(payload.subfolder).trim();
      if (payload.label && String(payload.label).trim()) body.label = String(payload.label).trim();
      if (payload.adapter_id && String(payload.adapter_id).trim()) body.adapter_id = String(payload.adapter_id).trim();

      try {
        await bridge.runExclusive(`Loading LoRA adapter ${body.label || pathOrRepo}…`, async () => {
          const res = await bridge.api('adapters/load', body);
          if (Array.isArray(res?.adapters)) {
            applyAdapterState({ ...state.adaptersState, ...res, base_loaded: true });
          } else {
            await refreshAdapters();
          }
          const loadedLabel = res?.adapter?.label || res?.label || body.label || pathOrRepo;
          setBanner('adapters-status', `Loaded LoRA adapter "${loadedLabel}" (base weights untouched).`);
        });
      } catch (error) {
        setBanner('adapters-status', `Adapter load failed: ${error.message || error}`, true);
      }
    }

    async function activateAdapter(adapterId, scale = 1.0) {
      try {
        await bridge.runExclusive(adapterId ? `Activating LoRA adapter ${adapterId}…` : 'Deactivating LoRA adapter (returning to base)…', async () => {
          const res = await bridge.api('adapters/activate', { adapter_id: adapterId, scale });
          applyAdapterState({ ...state.adaptersState, ...res });
          setBanner('adapters-status', adapterId ? `Active adapter: ${adapterId} (scale ${fmtNum(scale, 3)}).` : 'Returned to base model (no LoRA hooks active).');
        });
      } catch (error) {
        setBanner('adapters-status', `Adapter activation failed: ${error.message || error}`, true);
      }
    }

    async function unloadAdapter(adapterId) {
      try {
        await bridge.runExclusive(`Unloading LoRA adapter ${adapterId}…`, async () => {
          const res = await bridge.api('adapters/unload', { adapter_id: adapterId });
          if (Array.isArray(res?.adapters)) {
            applyAdapterState({
              ...state.adaptersState,
              adapters: res.adapters,
              active_adapter_id: state.adaptersState.active_adapter_id === adapterId ? null : state.adaptersState.active_adapter_id,
            });
          } else {
            await refreshAdapters();
          }
          const hooksRem = res?.hooks_remaining;
          setBanner('adapters-status', `Unloaded "${adapterId}"${hooksRem !== undefined ? ` · hooks remaining: ${hooksRem}` : ''}.`);
        });
      } catch (error) {
        setBanner('adapters-status', `Adapter unload failed: ${error.message || error}`, true);
      }
    }

    /* ====================================================================
       3. Dataset Prompt & Trace Picker (Query Dock)
       ==================================================================== */

    function populateDatasetPresetDropdown() {
      const sel = $('hf-dataset-preset');
      if (!sel) return;
      const prev = sel.value;
      sel.replaceChildren();
      const customOpt = document.createElement('option');
      customOpt.value = '';
      customOpt.textContent = 'Custom Hugging Face dataset…';
      sel.append(customOpt);

      state.presets.datasets.forEach((ds, idx) => {
        const opt = document.createElement('option');
        opt.value = String(idx);
        const splitHint = ds.split ? ` [${ds.split}]` : '';
        opt.textContent = `${ds.label || ds.title || ds.repo_id}${splitHint}`;
        sel.append(opt);
      });

      if (prev && Array.from(sel.options).some((o) => o.value === prev)) {
        sel.value = prev;
      } else if (state.presets.datasets.length && !$('hf-dataset-repo').value.trim()) {
        sel.value = '0';
        applySelectedDatasetPreset(0);
      }
    }

    function applySelectedDatasetPreset(index) {
      const ds = state.presets.datasets[index];
      if (!ds) return;
      $('hf-dataset-repo').value = ds.repo_id || '';
      $('hf-dataset-config').value = ds.config || '';
      $('hf-dataset-split').value = ds.split || '';
    }

    function openDatasetPreset(ds) {
      const picker = $('hf-dataset-picker');
      if (picker) picker.open = true;
      bridge.openQueryDock();
      if (ds?.repo_id) $('hf-dataset-repo').value = ds.repo_id;
      if (ds?.config !== undefined) $('hf-dataset-config').value = ds.config || '';
      if (ds?.split !== undefined) $('hf-dataset-split').value = ds.split || '';
      state.datasetOffset = 0;
      loadDatasetItems(0);
    }

    async function loadDatasetItems(offset = 0) {
      const repoId = $('hf-dataset-repo')?.value.trim() || '';
      if (!repoId) {
        setBanner('hf-dataset-status', 'Choose a dataset preset or enter a Hugging Face dataset repo ID.', true);
        return;
      }
      const config = $('hf-dataset-config')?.value.trim() || '';
      const split = $('hf-dataset-split')?.value.trim() || '';
      const q = $('hf-dataset-query')?.value.trim() || '';

      const reqId = ++state.datasetRequest;
      state.datasetPending = true;
      state.datasetOffset = Math.max(0, offset);
      setBanner('hf-dataset-status', `Loading items from ${repoId}…`);
      syncDisabled();

      try {
        const params = new URLSearchParams({
          repo_id: repoId,
          offset: String(state.datasetOffset),
          limit: String(DATASET_LIMIT),
        });
        if (config) params.set('config', config);
        if (split) params.set('split', split);
        if (q) params.set('q', q);

        const data = await bridge.api(`hf/datasets?${params.toString()}`);
        if (reqId !== state.datasetRequest) return;
        state.datasetItems = Array.isArray(data?.items) ? data.items : [];
        state.datasetTotal = Number.isSafeInteger(data?.total) ? data.total : state.datasetItems.length;
        if (data?.search_mode === 'local_window_fallback') {
          const scanned = Number.isSafeInteger(data.scanned_rows) ? data.scanned_rows : 500;
          const dsRows = Number.isSafeInteger(data.dataset_rows) ? data.dataset_rows : null;
          if (data.search_complete === false) {
            setBanner('hf-dataset-status',
              `HF search index unavailable (503) — first ${scanned} rows searched${dsRows ? ` of ${dsRows}` : ''} (${state.datasetTotal} matches in scanned window).`);
          } else if (data.search_complete === true) {
            setBanner('hf-dataset-status',
              `HF search index unavailable (503) — local fallback scanned all ${scanned} rows (${state.datasetTotal} matches).`);
          } else {
            setBanner('hf-dataset-status',
              `HF search index unavailable (503) — first ${scanned} rows searched locally (${state.datasetTotal} matches).`);
          }
        } else {
          setBanner('hf-dataset-status', state.datasetItems.length ? '' : 'No matching items found in this dataset slice.');
        }
        renderDatasetItems();
      } catch (error) {
        if (reqId !== state.datasetRequest) return;
        state.datasetItems = [];
        state.datasetTotal = 0;
        renderDatasetItems();
        setBanner('hf-dataset-status', `Dataset load failed: ${error.message || error}`, true);
      } finally {
        if (reqId === state.datasetRequest) {
          state.datasetPending = false;
          syncDisabled();
        }
      }
    }

    function renderDatasetItems() {
      const list = $('hf-dataset-list');
      const page = $('hf-dataset-page');
      if (!list) return;
      list.replaceChildren();

      if (page) {
        page.textContent = state.datasetTotal
          ? `${state.datasetOffset + 1}–${Math.min(state.datasetOffset + state.datasetItems.length, state.datasetTotal)} of ${state.datasetTotal}`
          : '0 items';
      }

      for (const item of state.datasetItems) {
        if (!item || typeof item !== 'object') continue;
        const card = el('div', 'hf-dataset-item');
        const head = el('div', 'hf-dataset-item-head');
        head.append(el('strong', '', item.title || item.id || 'Untitled item'));
        if (item.metadata && typeof item.metadata.correct === 'boolean') {
          head.append(el('span', `mlg-pill ${item.metadata.correct ? 'ok' : 'warn'}`, item.metadata.correct ? 'solved' : 'unsolved'));
        }
        card.append(head);
        card.append(el('div', 'hf-dataset-prompt-preview', item.prompt || '(no prompt text)'));

        const actions = el('div', 'hf-card-actions');
        const useBtn = el('button', 'secondary', 'Use prompt');
        useBtn.type = 'button';
        useBtn.addEventListener('click', () => selectDatasetItem(item, false));

        const cmpBtn = el('button', 'quiet', 'Compare →');
        cmpBtn.type = 'button';
        cmpBtn.addEventListener('click', () => selectDatasetItem(item, true));

        actions.append(useBtn, cmpBtn);
        card.append(actions);
        list.append(card);
      }
      syncDisabled();
    }

    function selectDatasetItem(item, openCompare) {
      state.selectedDatasetItem = item;
      const text = typeof item.prompt === 'string' ? item.prompt : '';
      bridge.setPromptText(text);
      const cmpPrompt = $('compare-prompt');
      if (cmpPrompt) cmpPrompt.value = text;
      renderSelectedDatasetRef(item);
      if (openCompare) bridge.openCompareView();
    }

    function renderSelectedDatasetRef(item) {
      const box = $('hf-dataset-selected-ref');
      if (!box) return;
      box.replaceChildren();
      if (!item) { box.hidden = true; return; }
      box.hidden = false;

      const head = el('div', 'hf-dataset-item-head');
      head.append(el('strong', '', `Loaded trace: ${item.title || item.id || 'Item'}`));
      const clearBtn = el('button', 'quiet', '×');
      clearBtn.type = 'button';
      clearBtn.setAttribute('aria-label', 'Dismiss loaded dataset reference');
      clearBtn.addEventListener('click', () => { state.selectedDatasetItem = null; renderSelectedDatasetRef(null); });
      head.append(clearBtn);
      box.append(head);

      if (item.expected_answer !== undefined && item.expected_answer !== null && item.expected_answer !== '') {
        box.append(el('p', 'hint', `Expected answer: ${typeof item.expected_answer === 'string' ? item.expected_answer : JSON.stringify(item.expected_answer)}`));
      }
      if (item.reasoning_preview) {
        const det = el('details', 'options');
        det.append(el('summary', '', 'Recorded reasoning trace'));
        det.append(el('pre', '', String(item.reasoning_preview)));
        box.append(det);
      }
      if (item.response_preview) {
        const det = el('details', 'options');
        det.append(el('summary', '', 'Recorded response'));
        det.append(el('pre', '', String(item.response_preview)));
        box.append(det);
      }
      if (item.metadata && Object.keys(item.metadata).length) {
        const det = el('details', 'options');
        det.append(el('summary', '', 'Item metadata'));
        det.append(el('pre', '', JSON.stringify(item.metadata, null, 2)));
        box.append(det);
      }
    }

    /* ====================================================================
       4. Side-by-Side Compare View
       ==================================================================== */

    function ensureRecipeDefaults(side) {
      const adapters = state.adaptersState.adapters || [];
      if (!state.recipes[side].length && adapters.length) {
        const first = adapters[0].adapter_id;
        const second = (adapters[1] || adapters[0]).adapter_id;
        state.recipes[side] = [
          { adapter_id: first, scale: 1.0, rank_slice: '' },
          { adapter_id: second, scale: adapters.length > 1 ? -1.0 : 1.0, rank_slice: '' },
        ];
      }
    }

    function renderRecipeRows(side) {
      const list = $(`compare-${side}-recipe-list`);
      if (!list) return;
      list.replaceChildren();
      const adapters = state.adaptersState.adapters || [];
      const terms = state.recipes[side];
      if (!adapters.length) {
        list.append(el('p', 'hint', 'Load one or more LoRA adapters to compose a multi-adapter recipe.'));
        return;
      }
      terms.forEach((term, idx) => {
        if (!adapters.some((a) => a.adapter_id === term.adapter_id)) {
          term.adapter_id = adapters[idx % adapters.length].adapter_id;
        }
        const row = el('div', 'triad-cond-row');
        const sel = document.createElement('select');
        sel.setAttribute('aria-label', `Condition ${side.toUpperCase()} term ${idx + 1} adapter`);
        for (const a of adapters) {
          const opt = document.createElement('option');
          opt.value = a.adapter_id;
          opt.textContent = `${a.label || a.adapter_id} (r=${a.rank ?? '?'})`;
          sel.append(opt);
        }
        sel.value = term.adapter_id;
        sel.addEventListener('change', () => { term.adapter_id = sel.value; });

        const scaleInput = document.createElement('input');
        scaleInput.type = 'number';
        scaleInput.step = '0.1';
        scaleInput.min = '-100';
        scaleInput.max = '100';
        scaleInput.value = String(term.scale ?? 1.0);
        scaleInput.title = 'Signed scalar weight (alpha)';
        scaleInput.setAttribute('aria-label', `Condition ${side.toUpperCase()} term ${idx + 1} weight`);
        scaleInput.addEventListener('input', () => { term.scale = Number(scaleInput.value); });

        const sliceInput = document.createElement('input');
        sliceInput.type = 'text';
        sliceInput.placeholder = 'slice (opt)';
        sliceInput.value = term.rank_slice || '';
        sliceInput.setAttribute('aria-label', `Condition ${side.toUpperCase()} term ${idx + 1} rank slice`);
        sliceInput.addEventListener('input', () => { term.rank_slice = sliceInput.value; });

        const rmBtn = el('button', 'quiet', '×');
        rmBtn.type = 'button';
        rmBtn.disabled = terms.length <= 2;
        rmBtn.title = terms.length <= 2 ? 'A multi-adapter recipe needs at least 2 terms' : 'Remove term';
        rmBtn.addEventListener('click', () => {
          if (terms.length > 2) {
            terms.splice(idx, 1);
            renderRecipeRows(side);
          }
        });
        row.append(sel, scaleInput, sliceInput, rmBtn);
        list.append(row);
      });
    }

    function syncConditionFields(side) {
      const kind = $(`compare-${side}-kind`)?.value || 'base';
      const adapterWrap = $(`compare-${side}-adapter-wrap`);
      const scaleWrap = $(`compare-${side}-scale-wrap`);
      const rankWrap = $(`compare-${side}-rank-wrap`);
      const recipeWrap = $(`compare-${side}-recipe-wrap`);
      const pathWrap = $(`compare-${side}-path-wrap`);
      if (adapterWrap) adapterWrap.hidden = kind !== 'adapter';
      if (scaleWrap) scaleWrap.hidden = kind !== 'adapter';
      if (rankWrap) rankWrap.hidden = kind !== 'adapter';
      if (recipeWrap) {
        recipeWrap.hidden = kind !== 'adapter_recipe';
        if (kind === 'adapter_recipe') {
          ensureRecipeDefaults(side);
          renderRecipeRows(side);
        }
      }
      if (pathWrap) pathWrap.hidden = kind !== 'checkpoint';
    }

    function syncConditionAdapterSelects() {
      const adapters = state.adaptersState.adapters || [];
      for (const side of ['a', 'b']) {
        const sel = $(`compare-${side}-adapter`);
        if (!sel) continue;
        const prev = sel.value;
        sel.replaceChildren();
        if (!adapters.length) {
          const opt = document.createElement('option');
          opt.value = '';
          opt.textContent = 'No LoRA adapters loaded…';
          sel.append(opt);
        } else {
          for (const a of adapters) {
            const opt = document.createElement('option');
            opt.value = a.adapter_id;
            opt.textContent = `${a.label || a.adapter_id} (r=${a.rank ?? '?'})`;
            sel.append(opt);
          }
          if (prev && adapters.some((a) => a.adapter_id === prev)) {
            sel.value = prev;
          } else if (side === 'b') {
            sel.value = adapters[0].adapter_id;
            // Convenience: if B is still on base and an adapter just got loaded, keep user choice unless untouched
          } else {
            sel.value = adapters[0].adapter_id;
          }
        }
      }
      renderRecipeRows('a');
      renderRecipeRows('b');
      renderQuickRecipes();
    }

    function applyQuickRecipe(condA, condB) {
      const applySide = (side, cfg) => {
        if (!cfg) return;
        const kindEl = $(`compare-${side}-kind`);
        if (kindEl) kindEl.value = cfg.kind;
        if (cfg.kind === 'adapter') {
          if ($(`compare-${side}-adapter`)) $(`compare-${side}-adapter`).value = cfg.adapter_id;
          if ($(`compare-${side}-scale`)) $(`compare-${side}-scale`).value = String(cfg.scale ?? 1.0);
          if ($(`compare-${side}-rank-slice`)) {
            $(`compare-${side}-rank-slice`).value = Array.isArray(cfg.rank_slice)
              ? `${cfg.rank_slice[0]}:${cfg.rank_slice[1]}`
              : (cfg.rank_slice || '');
          }
        } else if (cfg.kind === 'adapter_recipe' && Array.isArray(cfg.adapters)) {
          state.recipes[side] = cfg.adapters.map((t) => ({
            adapter_id: t.adapter_id,
            scale: t.scale ?? 1.0,
            rank_slice: Array.isArray(t.rank_slice) ? `${t.rank_slice[0]}:${t.rank_slice[1]}` : (t.rank_slice || ''),
          }));
        }
        syncConditionFields(side);
      };
      applySide('a', condA);
      applySide('b', condB);
    }

    function renderQuickRecipes() {
      const bar = $('compare-recipes');
      if (!bar) return;
      const adapters = state.adaptersState.adapters || [];
      bar.replaceChildren();
      if (!adapters.length) {
        bar.hidden = true;
        return;
      }
      bar.hidden = false;
      bar.append(el('span', 'compare-recipes-label', 'Quick recipes:'));

      const active = adapters.find((a) => a.adapter_id === state.adaptersState.active_adapter_id) || adapters[0];
      const other = adapters.find((a) => a.adapter_id !== active.adapter_id) || null;

      const addRecipe = (label, title, condA, condB) => {
        const btn = el('button', 'compare-recipe-btn', label);
        btn.type = 'button';
        btn.title = title;
        btn.disabled = state.busy;
        btn.addEventListener('click', () => applyQuickRecipe(condA, condB));
        bar.append(btn);
      };

      addRecipe(
        `Base vs ${active.label || active.adapter_id}`,
        'Compare unadapted base model against this LoRA adapter',
        { kind: 'base' },
        { kind: 'adapter', adapter_id: active.adapter_id, scale: 1.0 },
      );

      if (other) {
        addRecipe(
          `${active.label || active.adapter_id} vs ${other.label || other.adapter_id}`,
          'Compare two loaded LoRA adapters head-to-head on the same base model',
          { kind: 'adapter', adapter_id: active.adapter_id, scale: 1.0 },
          { kind: 'adapter', adapter_id: other.adapter_id, scale: 1.0 },
        );
        addRecipe(
          `Superposition: Base vs (${active.label || active.adapter_id} − ${other.label || other.adapter_id})`,
          'Compose +1·A − 1·B simultaneously in LoRA weight space and compare against base',
          { kind: 'base' },
          { kind: 'adapter_recipe', adapters: [
            { adapter_id: active.adapter_id, scale: 1.0 },
            { adapter_id: other.adapter_id, scale: -1.0 },
          ] },
        );
        addRecipe(
          `Superposition: Base vs (${active.label || active.adapter_id} + ${other.label || other.adapter_id})`,
          'Compose +1·A + 1·B simultaneously in LoRA weight space and compare against base',
          { kind: 'base' },
          { kind: 'adapter_recipe', adapters: [
            { adapter_id: active.adapter_id, scale: 1.0 },
            { adapter_id: other.adapter_id, scale: 1.0 },
          ] },
        );
      }

      addRecipe(
        `Polarity: ${active.label || active.adapter_id} (+1 vs −1)`,
        'Compare positive (+1.0) vs negated (−1.0) LoRA scale to test directional symmetry',
        { kind: 'adapter', adapter_id: active.adapter_id, scale: 1.0 },
        { kind: 'adapter', adapter_id: active.adapter_id, scale: -1.0 },
      );
    }

    function readCondition(side) {
      const kind = $(`compare-${side}-kind`).value;
      if (kind === 'base') return { kind: 'base' };
      if (kind === 'adapter') {
        const adapterId = $(`compare-${side}-adapter`).value;
        if (!adapterId) throw new Error(`Condition ${side.toUpperCase()}: load and select a LoRA adapter first.`);
        const scale = Number($(`compare-${side}-scale`).value);
        if (!Number.isFinite(scale)) throw new Error(`Condition ${side.toUpperCase()}: adapter scale must be finite.`);
        const cond = { kind: 'adapter', adapter_id: adapterId, scale };
        const rawSlice = $(`compare-${side}-rank-slice`)?.value || '';
        const slice = parseRankSlice(rawSlice, `Condition ${side.toUpperCase()} rank slice`);
        if (slice) cond.rank_slice = slice;
        return cond;
      }
      if (kind === 'adapter_recipe') {
        ensureRecipeDefaults(side);
        const terms = state.recipes[side];
        if (!Array.isArray(terms) || terms.length < 2) {
          throw new Error(`Condition ${side.toUpperCase()}: add at least 2 adapter terms for a multi-adapter recipe.`);
        }
        const adapters = terms.map((term, idx) => {
          if (!term.adapter_id) throw new Error(`Condition ${side.toUpperCase()} term ${idx + 1}: select a loaded adapter.`);
          const scale = Number(term.scale);
          if (!Number.isFinite(scale)) throw new Error(`Condition ${side.toUpperCase()} term ${idx + 1}: scale must be finite.`);
          const out = { adapter_id: term.adapter_id, scale };
          const slice = parseRankSlice(term.rank_slice || '', `Condition ${side.toUpperCase()} term ${idx + 1} rank slice`);
          if (slice) out.rank_slice = slice;
          return out;
        });
        return { kind: 'adapter_recipe', adapters };
      }
      if (kind === 'checkpoint') {
        const path = $(`compare-${side}-path`).value.trim();
        if (!path) throw new Error(`Condition ${side.toUpperCase()}: enter a local checkpoint folder path.`);
        return { kind: 'checkpoint', path };
      }
      throw new Error(`Condition ${side.toUpperCase()}: unsupported kind "${kind}".`);
    }

    function swapConditions() {
      const fields = ['kind', 'adapter', 'scale', 'rank-slice', 'path'];
      for (const f of fields) {
        const aEl = $(`compare-a-${f}`);
        const bEl = $(`compare-b-${f}`);
        if (!aEl || !bEl) continue;
        const tmp = aEl.value;
        aEl.value = bEl.value;
        bEl.value = tmp;
      }
      const tmpRecipe = state.recipes.a;
      state.recipes.a = state.recipes.b;
      state.recipes.b = tmpRecipe;
      syncConditionFields('a');
      syncConditionFields('b');
    }

    function buildComparePayload(includeIntervention = false) {
      const prompt = ($('compare-prompt')?.value || '').trim();
      if (!prompt) throw new Error('Enter a prompt to compare.');

      const condition_a = readCondition('a');
      const condition_b = readCondition('b');

      const rawLayers = ($('compare-layers')?.value || '').trim();
      let layers = 'all';
      if (rawLayers && rawLayers.toLowerCase() !== 'all') {
        const terms = rawLayers.split(',').map((s) => s.trim()).filter(Boolean);
        if (!terms.length || terms.some((s) => !/^\d+$/.test(s))) {
          throw new Error('Layers must be "all" or comma-separated non-negative integers (e.g. 0, 4, 8).');
        }
        layers = Array.from(new Set(terms.map(Number)));
      }

      const checkedTargets = Array.from(document.querySelectorAll('#compare-targets input:checked'), (el) => el.value);
      const allTargets = Array.from(document.querySelectorAll('#compare-targets input'));
      if (!checkedTargets.length) throw new Error('Select at least one site target (attention, mlp, or block).');
      const targets = checkedTargets.length === allTargets.length ? 'auto' : checkedTargets;

      const maxNew = Number($('compare-max-tokens')?.value || 1);
      if (!Number.isSafeInteger(maxNew) || maxNew < 1 || maxNew > 64) {
        throw new Error('Max new tokens must be a whole number from 1 to 64.');
      }

      const body = { prompt, condition_a, condition_b, layers, targets, max_new_tokens: maxNew };

      if (includeIntervention) {
        const target_condition = $('compare-int-target').value;
        const operation = $('compare-int-op').value;
        const layer = Number($('compare-int-layer').value);
        const site = $('compare-int-site').value;
        const token_position = Number($('compare-int-pos').value);
        if (!Number.isSafeInteger(layer) || layer < 0) throw new Error('Intervention layer must be a non-negative integer.');
        if (!Number.isSafeInteger(token_position) || token_position < 0) throw new Error('Intervention token position must be a non-negative integer.');
        if (!site) throw new Error('Choose an intervention site.');

        const intervention = { target_condition, layer, site, token_position, operation };
        if (operation === 'patch_from_other') {
          const alpha = Number($('compare-int-alpha').value);
          if (!Number.isFinite(alpha)) throw new Error('Patch alpha must be a finite number.');
          intervention.alpha = alpha;
        } else if (operation === 'add' || operation === 'replace') {
          const feature_index = Number($('compare-int-feature').value);
          const value = Number($('compare-int-value').value);
          if (!Number.isSafeInteger(feature_index) || feature_index < 0) throw new Error('Feature index must be a non-negative integer.');
          if (!Number.isFinite(value)) throw new Error('Intervention value must be a finite number.');
          intervention.feature_index = feature_index;
          intervention.value = value;
        }
        body.intervention = intervention;
      }

      return body;
    }

    async function runCompare(withIntervention = false) {
      let body;
      try {
        body = buildComparePayload(withIntervention);
      } catch (err) {
        setBanner('compare-status', err.message || String(err), true);
        return;
      }

      setBanner('compare-status', withIntervention ? 'Running side-by-side comparison with controlled intervention…' : 'Running side-by-side comparison…');
      try {
        await bridge.runExclusive(withIntervention ? 'Running comparison + intervention…' : 'Running side-by-side comparison…', async () => {
          const result = await bridge.api('compare', body);
          state.compareResult = result;
          setBanner('compare-status', '');
          if (withIntervention && result?.intervention_result) {
            recordInterventionLedger(result);
          }
          initializeSelectionFromResult(result);
          renderCompareResult();
          distillApi?.onCompareChanged?.();
          await loadCompareDetail(0);
        });
      } catch (error) {
        setBanner('compare-status', `Comparison failed: ${error.message || error}`, true);
      }
    }

    function initializeSelectionFromResult(res) {
      const tokens = Array.isArray(res?.tokens) ? res.tokens : [];
      state.selectedPosition = tokens.length ? (tokens[tokens.length - 1].position ?? tokens.length - 1) : 0;

      const diffs = Array.isArray(res?.layer_diffs) ? res.layer_diffs : [];
      if (diffs.length) {
        const metricKey = state.metric;
        let best = diffs[0];
        let bestVal = -Infinity;
        for (const d of diffs) {
          const val = Number(d[metricKey]);
          if (Number.isFinite(val) && val > bestVal) {
            bestVal = val;
            best = d;
          }
        }
        state.selectedLayer = best.layer;
        state.selectedSite = best.site;
      } else {
        state.selectedLayer = null;
        state.selectedSite = null;
      }
      state.detailOffset = 0;
      syncInterventionTargetsFromSelection();
    }

    function syncInterventionTargetsFromSelection() {
      if (state.selectedLayer !== null && $('compare-int-layer')) $('compare-int-layer').value = String(state.selectedLayer);
      if (state.selectedSite && $('compare-int-site')) {
        const sel = $('compare-int-site');
        if (!Array.from(sel.options).some((o) => o.value === state.selectedSite)) {
          const opt = document.createElement('option');
          opt.value = state.selectedSite;
          opt.textContent = state.selectedSite;
          sel.append(opt);
        }
        sel.value = state.selectedSite;
      }
      if ($('compare-int-pos')) $('compare-int-pos').value = String(state.selectedPosition ?? 0);
    }

    function syncInterventionFields() {
      const op = $('compare-int-op')?.value || 'patch_from_other';
      const alphaWrap = $('compare-int-alpha-wrap');
      const featWrap = $('compare-int-feature-wrap');
      const valWrap = $('compare-int-value-wrap');
      if (alphaWrap) alphaWrap.hidden = op !== 'patch_from_other';
      if (featWrap) featWrap.hidden = op !== 'add' && op !== 'replace';
      if (valWrap) valWrap.hidden = op !== 'add' && op !== 'replace';
    }

    function renderCompareResult() {
      const res = state.compareResult;
      const container = $('compare-results');
      if (!container) return;
      if (!res) { container.hidden = true; syncDisabled(); return; }
      container.hidden = false;

      renderControlsBar(res);
      renderTokenStrip(res);
      syncPropagationSiteOptions(res);
      renderDepthSummary(res);
      renderHeatmap(res);
      renderPropagationMatrix(res);
      renderDepthCurves(res);
      updateVizPanelsVisibility();
      renderPerPositionStrip(res);
      renderLogitShift(res);
      renderInterventionResult(res);
      renderInterventionLedger();
      syncDisabled();
    }

    function conditionSummaryLabel(cond, fallback) {
      if (!cond) return fallback;
      if (cond.kind === 'base') return 'Base model';
      if (cond.kind === 'adapter') {
        const scaleTxt = cond.scale !== undefined ? ` ×${fmtNum(cond.scale, 3)}` : '';
        const sliceTxt = Array.isArray(cond.rank_slice) ? ` r[${cond.rank_slice[0]}:${cond.rank_slice[1]}]` : '';
        return `LoRA: ${cond.label || cond.adapter_id || '?'}${scaleTxt}${sliceTxt}`;
      }
      if (cond.kind === 'adapter_recipe') {
        if (cond.label) return `Recipe: ${cond.label}`;
        const terms = Array.isArray(cond.adapters) ? cond.adapters : [];
        return `Recipe: ${terms.map((t) => `${fmtSigned(t.scale, 3)}*${t.label || t.adapter_id}`).join(' ')}`;
      }
      if (cond.kind === 'checkpoint') return `Checkpoint: ${cond.name || cond.path || '?'}`;
      return fallback;
    }

    function renderControlsBar(res) {
      const bar = $('compare-controls-bar');
      if (!bar) return;
      bar.replaceChildren();

      bar.append(el('span', 'mlg-pill cond-a', `A: ${conditionSummaryLabel(res.condition_a, 'A')}`));
      bar.append(el('span', 'mlg-pill cond-b', `B: ${conditionSummaryLabel(res.condition_b, 'B')}`));

      const c = res.controls || {};
      const hooksOk = c.hooks_remaining_before === 0 && c.hooks_remaining_after === 0;
      const hooksKnown = c.hooks_remaining_before !== undefined || c.hooks_remaining_after !== undefined;
      if (hooksKnown) {
        bar.append(el('span', `mlg-pill ${hooksOk ? 'ok' : 'err'}`,
          hooksOk ? 'Hooks: 0 before / 0 after' : `HOOK LEAK: ${c.hooks_remaining_before ?? '?'} → ${c.hooks_remaining_after ?? '?'}`));
      }
      if (c.base_weights_unchanged !== undefined) {
        bar.append(el('span', `mlg-pill ${c.base_weights_unchanged ? 'ok' : 'err'}`,
          c.base_weights_unchanged ? 'Base weights unchanged' : 'BASE WEIGHTS MUTATED'));
      }
      if (c.token_ids_aligned !== undefined) {
        bar.append(el('span', `mlg-pill ${c.token_ids_aligned ? 'ok' : 'warn'}`,
          c.token_ids_aligned ? 'Tokens aligned' : 'Tokenizer mismatch'));
      }
      if (Number.isFinite(res.vram_bytes) && res.vram_bytes > 0) {
        bar.append(el('span', 'mlg-pill', `VRAM: ${fmtBytes(res.vram_bytes)}`));
      }
      if (res.compare_id) {
        bar.append(el('span', 'mlg-pill', `id: ${String(res.compare_id).slice(0, 12)}`));
      }
      const jumpLens = el('button', 'compare-recipe-btn obs-jump-btn', 'Diff Logit Lens →');
      jumpLens.type = 'button';
      jumpLens.title = 'Open Differential Logit Lens & DLA for this comparison (0 extra forwards)';
      jumpLens.addEventListener('click', () => {
        setObsTab('lens');
        distillApi?.runDiffLens?.();
      });
      const jumpSweep = el('button', 'compare-recipe-btn obs-jump-btn', 'Causal Sweep →');
      jumpSweep.type = 'button';
      jumpSweep.title = 'Open Automated Causal Patching Sweep for these conditions';
      jumpSweep.addEventListener('click', () => setObsTab('sweep'));
      bar.append(jumpLens, jumpSweep);
    }

    function renderTokenStrip(res) {
      const strip = $('compare-token-strip');
      if (!strip) return;
      strip.replaceChildren();
      const tokens = Array.isArray(res.tokens) ? res.tokens : [];
      if (!tokens.length) {
        strip.append(el('p', 'hint', 'No token sequence reported.'));
        return;
      }
      for (const tok of tokens) {
        const pos = tok.position;
        const btn = el('button', 'compare-tok-chip');
        btn.type = 'button';
        btn.setAttribute('aria-pressed', String(pos === state.selectedPosition));
        btn.append(el('span', '', visibleToken(tok.text)));
        btn.append(el('small', '', `p${pos} · #${tok.token_id ?? '?'}`));
        btn.addEventListener('click', () => {
          state.selectedPosition = pos;
          state.detailOffset = 0;
          syncInterventionTargetsFromSelection();
          renderTokenStrip(res);
          renderPropagationMatrix(res);
          renderPerPositionStrip(res);
          loadCompareDetail(0);
        });
        strip.append(btn);
      }
    }

    function findSelectedLayerDiff(res) {
      const diffs = Array.isArray(res?.layer_diffs) ? res.layer_diffs : [];
      return diffs.find((d) => d.layer === state.selectedLayer && d.site === state.selectedSite) || null;
    }

    function renderHeatmap(res) {
      const head = $('compare-heatmap-head');
      const body = $('compare-heatmap-body');
      const legend = $('compare-heatmap-legend');
      if (!head || !body) return;
      head.replaceChildren();
      body.replaceChildren();

      const diffs = Array.isArray(res.layer_diffs) ? res.layer_diffs : [];
      if (!diffs.length) {
        body.append(el('tr', '', ''));
        if (legend) legend.textContent = 'No layer activation diffs returned.';
        return;
      }

      const layers = Array.isArray(res.layers) && res.layers.length
        ? [...res.layers]
        : Array.from(new Set(diffs.map((d) => d.layer))).sort((a, b) => a - b);
      const sites = Array.isArray(res.sites) && res.sites.length
        ? [...res.sites]
        : Array.from(new Set(diffs.map((d) => d.site)));

      const map = new Map();
      let maxVal = 0;
      for (const d of diffs) {
        map.set(`${d.layer}:${d.site}`, d);
        const v = Number(d[state.metric]);
        if (Number.isFinite(v) && v > maxVal) maxVal = v;
      }

      const trHead = document.createElement('tr');
      trHead.append(el('th', 'hm-layer', 'Layer'));
      for (const site of sites) trHead.append(el('th', '', site));
      head.append(trHead);

      for (const layer of layers) {
        const tr = document.createElement('tr');
        tr.append(el('th', 'hm-layer', `L${layer}`));
        for (const site of sites) {
          const td = document.createElement('td');
          const d = map.get(`${layer}:${site}`);
          if (!d) {
            td.append(el('span', 'hint', '—'));
          } else {
            const val = Number(d[state.metric]);
            const mag = maxVal > 0 && Number.isFinite(val) ? val / maxVal : 0;
            const bg = rampColor(mag);
            const btn = el('button', 'compare-hm-cell', fmtNum(val, 3));
            btn.type = 'button';
            btn.style.background = bg;
            btn.style.color = inkOn(bg);
            const isSel = layer === state.selectedLayer && site === state.selectedSite;
            btn.setAttribute('aria-current', String(isSel));
            btn.title = [
              `Layer ${layer} · ${site}`,
              `L2 Δ: ${fmtNum(d.l2_diff)}`,
              `Rel L2 Δ: ${fmtNum(d.rel_l2_diff)}`,
              `Cosine sim: ${fmtNum(d.cosine_sim)} (dist: ${fmtNum(d.cosine_dist)})`,
              `Max |Δ|: ${fmtNum(d.max_abs_diff)} · Mean |Δ|: ${fmtNum(d.mean_abs_diff)}`,
            ].join('\n');
            btn.addEventListener('click', () => {
              state.selectedLayer = layer;
              state.selectedSite = site;
              state.detailOffset = 0;
              syncInterventionTargetsFromSelection();
              renderHeatmap(res);
              renderPropagationMatrix(res);
              renderDepthCurves(res);
              renderPerPositionStrip(res);
              loadCompareDetail(0);
            });
            td.append(btn);
          }
          tr.append(td);
        }
        body.append(tr);
      }

      if (legend && state.vizMode === 'heatmap') {
        legend.replaceChildren();
        legend.append(el('span', '', `Scale (${state.metric}): 0`));
        const ramp = el('span', 'compare-ramp');
        for (const hex of RAMP) {
          const swatch = document.createElement('span');
          swatch.style.background = hex;
          ramp.append(swatch);
        }
        legend.append(ramp);
        legend.append(el('span', '', fmtNum(maxVal, 4)));
      }
    }

    function syncPropagationSiteOptions(res) {
      const sel = $('compare-prop-site');
      if (!sel) return;
      const sites = Array.isArray(res?.sites) && res.sites.length
        ? res.sites
        : Array.from(new Set((res?.layer_diffs || []).map((d) => d.site)));
      if (!sites.length) return;
      sel.replaceChildren();
      for (const s of sites) {
        const opt = document.createElement('option');
        opt.value = s;
        opt.textContent = s;
        sel.append(opt);
      }
      if (!sites.includes(state.propSite)) {
        state.propSite = sites.includes('block') ? 'block' : sites[0];
      }
      sel.value = state.propSite;
    }

    function updateVizPanelsVisibility() {
      const hm = $('compare-heatmap-panel');
      const prop = $('compare-propagation-panel');
      const curves = $('compare-curves-panel');
      const propWrap = $('compare-prop-site-wrap');
      const legend = $('compare-heatmap-legend');
      if (hm) hm.hidden = state.vizMode !== 'heatmap';
      if (prop) prop.hidden = state.vizMode !== 'propagation';
      if (curves) curves.hidden = state.vizMode !== 'curves';
      if (propWrap) propWrap.hidden = state.vizMode !== 'propagation';
      if (legend) legend.hidden = state.vizMode === 'curves';
      for (const [mode, id] of [['heatmap', 'compare-viz-heatmap'], ['propagation', 'compare-viz-propagation'], ['curves', 'compare-viz-curves']]) {
        $(id)?.setAttribute('aria-pressed', String(state.vizMode === mode));
      }
    }

    function renderDepthSummary(res) {
      const box = $('compare-depth-summary');
      if (!box) return;
      const diffs = Array.isArray(res?.layer_diffs) ? res.layer_diffs : [];
      box.replaceChildren();
      if (!diffs.length) { box.hidden = true; return; }
      box.hidden = false;

      let peak = diffs[0];
      let peakVal = -Infinity;
      let mlpSum = 0; let mlpCount = 0;
      let attnSum = 0; let attnCount = 0;
      let blockCosSum = 0; let blockCosCount = 0;

      for (const d of diffs) {
        const val = Number(d[state.metric]);
        if (Number.isFinite(val) && val > peakVal) { peakVal = val; peak = d; }
        if (d.site === 'mlp' && Number.isFinite(val)) { mlpSum += val; mlpCount += 1; }
        if (d.site === 'attention' && Number.isFinite(val)) { attnSum += val; attnCount += 1; }
        if (d.site === 'block' && Number.isFinite(d.cosine_dist)) { blockCosSum += d.cosine_dist; blockCosCount += 1; }
      }

      const kpis = [
        ['Peak divergence', `L${peak.layer} · ${peak.site} (${fmtNum(peakVal, 3)})`],
      ];

      if (mlpCount > 0 && attnCount > 0) {
        const mlpMean = mlpSum / mlpCount;
        const attnMean = attnSum / attnCount;
        const ratio = attnMean > 1e-12 ? mlpMean / attnMean : null;
        const tag = ratio === null ? '—' : ratio >= 1.25 ? 'MLP-dominant' : ratio <= 0.8 ? 'Attn-dominant' : 'Balanced';
        kpis.push(['MLP / Attn Δ ratio', ratio === null ? '—' : `${fmtNum(ratio, 3)}× (${tag})`]);
      }

      if (blockCosCount > 0) {
        kpis.push(['Mean block cos dist', fmtNum(blockCosSum / blockCosCount, 4)]);
      }

      const blockDiffs = diffs.filter((d) => d.site === 'block');
      const lastLayerDiff = blockDiffs.length ? blockDiffs[blockDiffs.length - 1] : diffs[diffs.length - 1];
      if (lastLayerDiff && Array.isArray(lastLayerDiff.per_position) && lastLayerDiff.per_position.length) {
        let bestPos = lastLayerDiff.per_position[0];
        for (const p of lastLayerDiff.per_position) {
          if (Number(p.l2_diff) > Number(bestPos.l2_diff)) bestPos = p;
        }
        const tok = (res.tokens || []).find((t) => t.position === bestPos.position);
        kpis.push(['Top final-layer token', `p${bestPos.position}${tok ? ` (${visibleToken(tok.text)})` : ''}`]);
      }

      for (const [label, val] of kpis) {
        const card = el('div', 'compare-kpi');
        card.append(el('span', '', label), el('strong', '', val));
        box.append(card);
      }
    }

    function renderPropagationMatrix(res) {
      const head = $('compare-prop-head');
      const body = $('compare-prop-body');
      const legend = $('compare-heatmap-legend');
      if (!head || !body) return;
      head.replaceChildren();
      body.replaceChildren();

      const diffs = Array.isArray(res?.layer_diffs) ? res.layer_diffs : [];
      const tokens = Array.isArray(res?.tokens) ? res.tokens : [];
      if (!diffs.length || !tokens.length) {
        if (state.vizMode === 'propagation' && legend) legend.textContent = 'No per-token propagation data available.';
        return;
      }

      const sites = Array.isArray(res.sites) && res.sites.length ? res.sites : Array.from(new Set(diffs.map((d) => d.site)));
      const activeSite = sites.includes(state.propSite) ? state.propSite : (sites.includes('block') ? 'block' : sites[0]);
      const posMetric = ['l2_diff', 'cosine_dist', 'max_abs_diff'].includes(state.metric) ? state.metric : 'l2_diff';

      const siteDiffs = diffs.filter((d) => d.site === activeSite).sort((a, b) => a.layer - b.layer);
      let maxVal = 0;
      for (const d of siteDiffs) {
        for (const p of d.per_position || []) {
          const v = Number(p[posMetric]);
          if (Number.isFinite(v) && v > maxVal) maxVal = v;
        }
      }

      const trHead = document.createElement('tr');
      trHead.append(el('th', 'hm-layer', `Layer (${activeSite})`));
      for (const tok of tokens) {
        const th = el('th', '', `${visibleToken(tok.text)}`);
        th.title = `Position ${tok.position} · token #${tok.token_id ?? '?'}`;
        trHead.append(th);
      }
      head.append(trHead);

      for (const d of siteDiffs) {
        const tr = document.createElement('tr');
        tr.append(el('th', 'hm-layer', `L${d.layer}`));
        const byPos = new Map((d.per_position || []).map((p) => [p.position, p]));
        for (const tok of tokens) {
          const td = document.createElement('td');
          const p = byPos.get(tok.position);
          if (!p) {
            td.append(el('span', 'hint', '—'));
          } else {
            const val = Number(p[posMetric]);
            const mag = maxVal > 0 && Number.isFinite(val) ? val / maxVal : 0;
            const bg = rampColor(mag);
            const btn = el('button', 'compare-hm-cell', fmtNum(val, 2));
            btn.type = 'button';
            btn.style.background = bg;
            btn.style.color = inkOn(bg);
            const isSel = d.layer === state.selectedLayer && activeSite === state.selectedSite && tok.position === state.selectedPosition;
            btn.setAttribute('aria-current', String(isSel));
            btn.title = `Layer ${d.layer} · ${activeSite} · pos ${tok.position} (${visibleToken(tok.text)})\nL2 Δ: ${fmtNum(p.l2_diff)}\nCosine dist: ${fmtNum(p.cosine_dist)}\nMax |Δ|: ${fmtNum(p.max_abs_diff)}`;
            btn.addEventListener('click', () => {
              state.selectedLayer = d.layer;
              state.selectedSite = activeSite;
              state.selectedPosition = tok.position;
              state.detailOffset = 0;
              syncInterventionTargetsFromSelection();
              renderTokenStrip(res);
              renderHeatmap(res);
              renderPropagationMatrix(res);
              renderDepthCurves(res);
              renderPerPositionStrip(res);
              loadCompareDetail(0);
            });
            td.append(btn);
          }
          tr.append(td);
        }
        body.append(tr);
      }

      if (legend && state.vizMode === 'propagation') {
        legend.replaceChildren();
        const note = posMetric !== state.metric ? ` (per-token uses ${posMetric})` : '';
        legend.append(el('span', '', `Propagation scale (${activeSite} · ${posMetric}${note}): 0`));
        const ramp = el('span', 'compare-ramp');
        for (const hex of RAMP) {
          const swatch = document.createElement('span');
          swatch.style.background = hex;
          ramp.append(swatch);
        }
        legend.append(ramp);
        legend.append(el('span', '', fmtNum(maxVal, 4)));
      }
    }

    function renderDepthCurves(res) {
      const legendBox = $('compare-curves-legend');
      const svgBox = $('compare-curves-svg');
      if (!svgBox) return;
      svgBox.replaceChildren();
      if (legendBox) legendBox.replaceChildren();

      const diffs = Array.isArray(res?.layer_diffs) ? res.layer_diffs : [];
      if (!diffs.length) {
        svgBox.append(el('p', 'hint', 'No layer depth data available.'));
        return;
      }

      const layers = Array.isArray(res.layers) && res.layers.length
        ? [...res.layers].sort((a, b) => a - b)
        : Array.from(new Set(diffs.map((d) => d.layer))).sort((a, b) => a - b);
      const sites = Array.isArray(res.sites) && res.sites.length
        ? [...res.sites]
        : Array.from(new Set(diffs.map((d) => d.site)));

      const COLORS = { attention: '#2a78d6', mlp: '#eb6834', block: '#1a1a19' };
      const byKey = new Map(diffs.map((d) => [`${d.layer}:${d.site}`, d]));

      let maxVal = 0;
      for (const d of diffs) {
        const v = Number(d[state.metric]);
        if (Number.isFinite(v) && v > maxVal) maxVal = v;
      }
      if (maxVal <= 0) maxVal = 1;

      if (legendBox) {
        for (const s of sites) {
          const item = el('span', 'compare-curve-key');
          const sw = el('span', 'compare-curve-swatch');
          sw.style.background = COLORS[s] || '#555555';
          item.append(sw, document.createTextNode(s));
          legendBox.append(item);
        }
        legendBox.append(el('span', 'hint', `Metric: ${state.metric} · Click any point to inspect that layer & site`));
      }

      const NS = 'http://www.w3.org/2000/svg';
      const svgEl = (tag, attrs) => {
        const node = document.createElementNS(NS, tag);
        for (const [k, v] of Object.entries(attrs || {})) node.setAttribute(k, String(v));
        return node;
      };

      const W = 720;
      const H = 220;
      const pad = { top: 18, right: 20, bottom: 32, left: 56 };
      const plotW = W - pad.left - pad.right;
      const plotH = H - pad.top - pad.bottom;

      const xFor = (idx) => (layers.length <= 1 ? pad.left + plotW / 2 : pad.left + (idx / (layers.length - 1)) * plotW);
      const yFor = (val) => pad.top + plotH - (Math.max(0, val) / maxVal) * plotH;

      const svg = svgEl('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': `Layer divergence curves for ${state.metric}` });

      // Horizontal gridlines & Y ticks
      for (let i = 0; i <= 4; i++) {
        const frac = i / 4;
        const y = pad.top + plotH * (1 - frac);
        svg.append(svgEl('line', {
          x1: pad.left, y1: y, x2: W - pad.right, y2: y,
          stroke: '#e2e0d8', 'stroke-width': 1, 'stroke-dasharray': i === 0 ? '' : '3 3',
        }));
        const label = svgEl('text', {
          x: pad.left - 8, y: y + 3.5, 'text-anchor': 'end',
          fill: '#6b6a66', 'font-size': 10, 'font-family': 'var(--mono)',
        });
        label.textContent = fmtNum(maxVal * frac, 3);
        svg.append(label);
      }

      // Vertical cursor for selected layer
      const selIdx = layers.indexOf(state.selectedLayer);
      if (selIdx >= 0) {
        const sx = xFor(selIdx);
        svg.append(svgEl('line', {
          x1: sx, y1: pad.top, x2: sx, y2: H - pad.bottom,
          stroke: '#1a1a19', 'stroke-width': 1, 'stroke-dasharray': '4 3', opacity: 0.45,
        }));
      }

      // X-axis layer ticks
      const step = Math.max(1, Math.ceil(layers.length / 12));
      for (let i = 0; i < layers.length; i++) {
        if (i % step === 0 || i === layers.length - 1) {
          const tx = svgEl('text', {
            x: xFor(i), y: H - 10, 'text-anchor': 'middle',
            fill: '#6b6a66', 'font-size': 10, 'font-family': 'var(--mono)',
          });
          tx.textContent = `L${layers[i]}`;
          svg.append(tx);
        }
      }

      // Polylines & clickable points per site
      for (const s of sites) {
        const color = COLORS[s] || '#555555';
        const pts = [];
        layers.forEach((layer, idx) => {
          const d = byKey.get(`${layer}:${s}`);
          const val = d ? Number(d[state.metric]) : NaN;
          if (Number.isFinite(val)) pts.push({ layer, idx, val, x: xFor(idx), y: yFor(val), d });
        });
        if (pts.length > 1) {
          svg.append(svgEl('polyline', {
            fill: 'none', stroke: color, 'stroke-width': s === 'block' ? 2.2 : 1.7,
            'stroke-linejoin': 'round', 'stroke-linecap': 'round',
            points: pts.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(' '),
          }));
        }
        for (const p of pts) {
          const isSel = p.layer === state.selectedLayer && s === state.selectedSite;
          const c = svgEl('circle', {
            cx: p.x.toFixed(1), cy: p.y.toFixed(1),
            r: isSel ? 5.5 : 3.3, fill: isSel ? '#ffffff' : color,
            stroke: color, 'stroke-width': isSel ? 2.5 : 1,
            class: 'compare-curve-node',
          });
          const title = svgEl('title', {});
          title.textContent = `L${p.layer} · ${s}\n${state.metric}: ${fmtNum(p.val, 5)}\nCosine dist: ${fmtNum(p.d.cosine_dist, 5)}`;
          c.append(title);
          c.addEventListener('click', () => {
            state.selectedLayer = p.layer;
            state.selectedSite = s;
            state.detailOffset = 0;
            syncInterventionTargetsFromSelection();
            renderHeatmap(res);
            renderPropagationMatrix(res);
            renderDepthCurves(res);
            renderPerPositionStrip(res);
            loadCompareDetail(0);
          });
          svg.append(c);
        }
      }

      svgBox.append(svg);
    }

    function renderPerPositionStrip(res) {
      const container = $('compare-pos-bars');
      const title = $('compare-pos-title');
      if (!container) return;
      container.replaceChildren();

      const d = findSelectedLayerDiff(res);
      if (title) {
        title.textContent = d
          ? `Per-token activation diff · Layer ${d.layer} · ${d.site}`
          : 'Select a cell in the heatmap to view per-position diffs.';
      }
      if (!d || !Array.isArray(d.per_position) || !d.per_position.length) {
        container.append(el('p', 'hint', 'No per-position breakdown available for this cell.'));
        return;
      }

      const posMetric = ['l2_diff', 'cosine_dist', 'max_abs_diff'].includes(state.metric) ? state.metric : 'l2_diff';
      const tokensByPos = new Map((res.tokens || []).map((t) => [t.position, t]));
      let maxVal = 0;
      for (const p of d.per_position) {
        const v = Number(p[posMetric]);
        if (Number.isFinite(v) && v > maxVal) maxVal = v;
      }

      for (const p of d.per_position) {
        const pos = p.position;
        const val = Number(p[posMetric]);
        const pct = maxVal > 0 && Number.isFinite(val) ? Math.max(4, Math.round((val / maxVal) * 100)) : 4;
        const tok = tokensByPos.get(pos);

        const btn = el('button', 'compare-pos-col');
        btn.type = 'button';
        btn.setAttribute('aria-pressed', String(pos === state.selectedPosition));
        btn.title = `Pos ${pos}${tok ? ` (${visibleToken(tok.text)})` : ''}\nL2 Δ: ${fmtNum(p.l2_diff)}\nCosine dist: ${fmtNum(p.cosine_dist)}\nMax |Δ|: ${fmtNum(p.max_abs_diff)}`;

        const track = el('span', 'compare-pos-bar-track');
        const fill = el('span', 'compare-pos-bar-fill');
        fill.style.height = `${pct}%`;
        track.append(fill);

        btn.append(track, el('small', '', tok ? visibleToken(tok.text) : `p${pos}`), el('small', '', fmtNum(val, 2)));
        btn.addEventListener('click', () => {
          state.selectedPosition = pos;
          state.detailOffset = 0;
          syncInterventionTargetsFromSelection();
          renderTokenStrip(res);
          renderPropagationMatrix(res);
          renderPerPositionStrip(res);
          loadCompareDetail(0);
        });
        container.append(btn);
      }
    }

    async function loadCompareDetail(offset = 0) {
      const res = state.compareResult;
      const body = $('compare-detail-body');
      const statsEl = $('compare-detail-stats');
      const moversEl = $('compare-top-movers');
      const titleEl = $('compare-detail-title');
      const pageEl = $('compare-detail-page');
      if (!res || state.selectedLayer === null || !state.selectedSite) return;

      const selectedDiff = findSelectedLayerDiff(res);
      if (titleEl) titleEl.textContent = `Layer ${state.selectedLayer} · ${state.selectedSite} · pos ${state.selectedPosition}`;

      if (moversEl) {
        moversEl.replaceChildren();
        const topFeats = Array.isArray(selectedDiff?.top_features) ? selectedDiff.top_features : [];
        if (topFeats.length) {
          const topPos = selectedDiff?.top_features_position;
          const posHint = Number.isInteger(topPos) ? `pos ${topPos}, ` : '';
          moversEl.append(el('span', 'hint', `Top Δ features (${posHint}click to target intervention):`));
          for (const f of topFeats.slice(0, 12)) {
            const btn = el('button', 'compare-mover-btn', `#${f.index}: ${fmtSigned(f.delta, 3)}`);
            btn.type = 'button';
            btn.title = `Feature ${f.index}\nA: ${fmtNum(f.a_val)}\nB: ${fmtNum(f.b_val)}\nΔ (B−A): ${fmtSigned(f.delta)}`;
            btn.addEventListener('click', () => pinFeatureToIntervention(f.index));
            moversEl.append(btn);
          }
        }
      }

      if (!res.compare_id) {
        renderDetailStats(statsEl, selectedDiff);
        if (body) body.replaceChildren();
        if (pageEl) pageEl.textContent = 'Full feature paging requires compare_id.';
        return;
      }

      const reqId = ++state.detailRequest;
      state.detailPending = true;
      state.detailOffset = Math.max(0, offset);
      setBanner('compare-detail-status', 'Loading per-feature activation diffs…');
      syncDisabled();

      try {
        const params = new URLSearchParams({
          compare_id: res.compare_id,
          layer: String(state.selectedLayer),
          site: String(state.selectedSite),
          position: String(state.selectedPosition),
          offset: String(state.detailOffset),
          limit: String(DETAIL_LIMIT),
        });
        const detail = await bridge.api(`compare/detail?${params.toString()}`);
        if (reqId !== state.detailRequest) return;

        renderDetailStats(statsEl, detail?.stats || selectedDiff);
        const features = Array.isArray(detail?.features) ? detail.features : [];
        state.detailTotal = Number.isSafeInteger(detail?.total) ? detail.total : features.length;

        if (body) {
          body.replaceChildren();
          for (const f of features) {
            const tr = document.createElement('tr');
            const idxTd = document.createElement('td');
            const idxBtn = el('button', 'quiet', String(f.index));
            idxBtn.type = 'button';
            idxBtn.title = 'Use this feature index in the intervention bar';
            idxBtn.addEventListener('click', () => pinFeatureToIntervention(f.index));
            idxTd.append(idxBtn);
            tr.append(idxTd);

            cell(tr, fmtNum(f.a_val, 5));
            cell(tr, fmtNum(f.b_val, 5));
            const deltaClass = typeof f.delta === 'number' ? (f.delta > 0 ? 'delta-pos' : f.delta < 0 ? 'delta-neg' : '') : '';
            cell(tr, fmtSigned(f.delta, 5), deltaClass);
            cell(tr, fmtNum(f.abs_delta ?? Math.abs(f.delta ?? NaN), 5));
            body.append(tr);
          }
        }

        if (pageEl) {
          pageEl.textContent = state.detailTotal
            ? `${state.detailOffset}–${Math.max(state.detailOffset, state.detailOffset + features.length - 1)} of ${state.detailTotal} features`
            : '0 features';
        }
        setBanner('compare-detail-status', '');
      } catch (error) {
        if (reqId !== state.detailRequest) return;
        renderDetailStats(statsEl, selectedDiff);
        setBanner('compare-detail-status', `Feature detail unavailable: ${error.message || error}`, true);
      } finally {
        if (reqId === state.detailRequest) {
          state.detailPending = false;
          syncDisabled();
        }
      }
    }

    function renderDetailStats(container, stats) {
      if (!container) return;
      container.replaceChildren();
      if (!stats) return;
      const items = [
        ['L2 Δ', fmtNum(stats.l2_diff, 4)],
        ['Rel L2 Δ', fmtNum(stats.rel_l2_diff, 4)],
        ['Cosine sim', fmtNum(stats.cosine_sim, 5)],
        ['Max |Δ|', fmtNum(stats.max_abs_diff, 4)],
      ];
      for (const [label, val] of items) {
        const kpi = el('div', 'compare-kpi');
        kpi.append(el('span', '', label), el('strong', '', val));
        container.append(kpi);
      }
    }

    function pinFeatureToIntervention(index) {
      const featInput = $('compare-int-feature');
      const opSel = $('compare-int-op');
      if (featInput) featInput.value = String(index);
      if (opSel && opSel.value !== 'add' && opSel.value !== 'replace') {
        opSel.value = 'add';
        syncInterventionFields();
      }
      $('compare-intervention-card')?.scrollIntoView({ block: 'nearest' });
    }

    function renderLogitShift(res) {
      const ls = res.logit_shift || {};
      const kpiBox = $('compare-divergence-kpis');
      if (kpiBox) {
        kpiBox.replaceChildren();
        const kpis = [
          ['KL(A ‖ B)', fmtNum(ls.kl_a_to_b, 4)],
          ['KL(B ‖ A)', fmtNum(ls.kl_b_to_a, 4)],
          ['JS Divergence', fmtNum(ls.js_divergence, 4)],
          ['Total Variation', fmtNum(ls.total_variation, 4)],
        ];
        for (const [label, val] of kpis) {
          const card = el('div', 'compare-kpi');
          card.append(el('span', '', label), el('strong', '', val));
          kpiBox.append(card);
        }
      }

      renderTopTokensBox('compare-top-a', 'Condition A top tokens', ls.a_top_tokens || [], false, res.condition_a?.generated_text);
      renderTopTokensBox('compare-top-b', 'Condition B top tokens', ls.b_top_tokens || [], true, res.condition_b?.generated_text);

      const shifts = Array.isArray(ls.top_shifts) ? ls.top_shifts : [];
      renderTornadoChart(shifts);

      const shiftBody = $('compare-shift-body');
      if (!shiftBody) return;
      shiftBody.replaceChildren();
      if (!shifts.length) {
        const tr = document.createElement('tr');
        const td = el('td', 'hint', 'No logit shift entries returned.');
        td.colSpan = 8;
        tr.append(td);
        shiftBody.append(tr);
        return;
      }

      for (const s of shifts) {
        const tr = document.createElement('tr');
        cell(tr, `${visibleToken(s.text)} · #${s.token_id ?? '?'}`);
        cell(tr, fmtPct(s.a_prob));
        cell(tr, fmtPct(s.b_prob));
        const dpClass = typeof s.delta_prob === 'number' ? (s.delta_prob > 0 ? 'delta-pos' : s.delta_prob < 0 ? 'delta-neg' : '') : '';
        cell(tr, fmtPct(s.delta_prob, true), dpClass);
        cell(tr, fmtNum(s.a_logit, 3));
        cell(tr, fmtNum(s.b_logit, 3));
        const dlClass = typeof s.delta_logit === 'number' ? (s.delta_logit > 0 ? 'delta-pos' : s.delta_logit < 0 ? 'delta-neg' : '') : '';
        cell(tr, fmtSigned(s.delta_logit, 3), dlClass);
        cell(tr, `${s.a_rank ?? '?'} → ${s.b_rank ?? '?'}`);
        shiftBody.append(tr);
      }
    }

    function renderTornadoChart(shifts) {
      const box = $('compare-tornado');
      if (!box) return;
      box.replaceChildren();
      if (!Array.isArray(shifts) || !shifts.length) {
        box.hidden = true;
        return;
      }
      box.hidden = false;
      const isLogit = state.shiftAxis === 'logit';
      const valOf = (s) => Number(isLogit ? s.delta_logit : s.delta_prob);
      const ranked = [...shifts]
        .filter((s) => Number.isFinite(valOf(s)))
        .sort((a, b) => Math.abs(valOf(b)) - Math.abs(valOf(a)))
        .slice(0, 10);

      let maxAbs = 0;
      for (const s of ranked) {
        const a = Math.abs(valOf(s));
        if (a > maxAbs) maxAbs = a;
      }
      if (maxAbs <= 0) maxAbs = 1;

      const head = el('div', 'compare-tornado-head');
      head.append(el('span', '', '← Favored by Condition A'), el('span', '', isLogit ? 'Top Δ Logit movers' : 'Top Δ Prob movers'), el('span', '', 'Favored by Condition B →'));
      box.append(head);

      for (const s of ranked) {
        const v = valOf(s);
        const pct = Math.min(100, Math.max(2, (Math.abs(v) / maxAbs) * 100));
        const row = el('div', 'compare-tornado-row');
        const tok = el('span', 'compare-tornado-tok', `${visibleToken(s.text)}`);
        tok.title = `${visibleToken(s.text)} · #${s.token_id ?? '?'}\nA: ${fmtPct(s.a_prob)} (logit ${fmtNum(s.a_logit, 3)})\nB: ${fmtPct(s.b_prob)} (logit ${fmtNum(s.b_logit, 3)})`;

        const left = el('div', 'compare-tornado-side left');
        const right = el('div', 'compare-tornado-side right');
        if (v < 0) {
          const bar = el('span', 'compare-tornado-bar neg');
          bar.style.width = `${pct.toFixed(1)}%`;
          left.append(bar);
        } else if (v > 0) {
          const bar = el('span', 'compare-tornado-bar pos');
          bar.style.width = `${pct.toFixed(1)}%`;
          right.append(bar);
        }

        const axis = el('span', 'compare-tornado-axis');
        const valEl = el('span', `compare-tornado-val ${v > 0 ? 'delta-pos' : v < 0 ? 'delta-neg' : ''}`,
          isLogit ? fmtSigned(v, 3) : fmtPct(v, true));
        row.append(tok, left, axis, right, valEl);
        box.append(row);
      }
    }

    function renderTopTokensBox(id, heading, tokens, isCondB, generatedText) {
      const box = $(id);
      if (!box) return;
      box.replaceChildren();
      box.className = `compare-tok-box${isCondB ? ' cond-b' : ''}`;
      box.append(el('h4', '', heading));
      if (!tokens.length) {
        box.append(el('p', 'hint', 'No tokens reported.'));
      } else {
        for (const t of tokens.slice(0, 8)) {
          const row = el('div', 'compare-tok-row');
          const prob = typeof t.prob === 'number' ? t.prob : (typeof t.probability === 'number' ? t.probability : null);
          const label = el('span', '', `${visibleToken(t.text)} #${t.token_id ?? '?'}`);
          label.title = `Token ID ${t.token_id ?? '?'} · logit ${fmtNum(t.logit, 4)}${t.logprob !== undefined ? ` · logprob ${fmtNum(t.logprob, 4)}` : ''}`;
          const bar = el('span', 'compare-tok-bar');
          const fill = document.createElement('span');
          fill.style.width = `${prob !== null && Number.isFinite(prob) ? Math.min(100, Math.max(2, prob * 100)) : 0}%`;
          bar.append(fill);
          const score = el('span', '', prob !== null ? fmtPct(prob) : fmtNum(t.logit, 3));
          row.append(label, bar, score);
          box.append(row);
        }
      }
      if (typeof generatedText === 'string' && generatedText.length) {
        const gen = el('div', 'compare-tok-gen');
        gen.append(el('span', '', 'Greedy output:'), document.createTextNode(generatedText));
        box.append(gen);
      }
    }

    function renderInterventionResult(res) {
      const box = $('compare-intervention-result');
      if (!box) return;
      box.replaceChildren();
      const ir = res.intervention_result;
      if (!ir) { box.hidden = true; return; }
      box.hidden = false;

      box.append(el('h4', '', 'Controlled Intervention Result'));
      const summaryParts = [];
      if (ir.target_condition) summaryParts.push(`Target: Condition ${String(ir.target_condition).toUpperCase()}`);
      if (ir.operation) summaryParts.push(`Op: ${ir.operation}`);
      if (ir.layer !== undefined) summaryParts.push(`L${ir.layer} · ${ir.site || '?'}`);
      if (ir.token_position !== undefined) summaryParts.push(`pos ${ir.token_position}`);
      if (ir.alpha !== undefined) summaryParts.push(`α=${fmtNum(ir.alpha, 3)}`);
      if (ir.feature_index !== undefined) summaryParts.push(`feat #${ir.feature_index}`);
      if (ir.value !== undefined) summaryParts.push(`val=${fmtNum(ir.value, 4)}`);
      if (Number.isFinite(ir.edit_l2)) summaryParts.push(`edit L2=${fmtNum(ir.edit_l2, 4)}`);
      if (summaryParts.length) box.append(el('p', 'hint', summaryParts.join(' · ')));

      const ctrl = ir.controls || {};
      const ctrlPills = el('div', 'compare-top-movers');
      if (Number.isFinite(ctrl.null_edit_max_abs_logit_delta)) {
        const ok = ctrl.null_edit_max_abs_logit_delta === 0;
        ctrlPills.append(el('span', `mlg-pill ${ok ? 'ok' : 'warn'}`, `Null control max |Δlogit|: ${fmtNum(ctrl.null_edit_max_abs_logit_delta, 4)}`));
      }
      if (Number.isFinite(ctrl.restored_max_abs_logit_delta)) {
        const ok = ctrl.restored_max_abs_logit_delta === 0;
        ctrlPills.append(el('span', `mlg-pill ${ok ? 'ok' : 'err'}`, `Restored max |Δlogit|: ${fmtNum(ctrl.restored_max_abs_logit_delta, 4)}`));
      }
      if (typeof ir.generated_text === 'string' && ir.generated_text.length) {
        ctrlPills.append(el('span', 'mlg-pill accent', `Edited output: ${ir.generated_text}`));
      }
      if (ctrlPills.children.length) box.append(ctrlPills);

      const restoration = computeRestorationMetrics(res, ir);
      if (restoration) {
        const rBox = el('div', 'compare-restoration-box');
        const rHead = el('div', 'compare-restoration-head');
        const donorLabel = ir.target_condition === 'a' ? 'Condition B' : 'Condition A';
        rHead.append(
          el('span', '', `Causal Gap Closed toward ${donorLabel}`),
          el('span', '', restoration.jsGapPct !== null
            ? `JS: ${fmtSigned(restoration.jsGapPct, 3)}% · TV: ${restoration.tvGapPct !== null ? `${fmtSigned(restoration.tvGapPct, 3)}%` : '—'}`
            : 'Baseline A vs B divergence ≈ 0'),
        );
        rBox.append(rHead);
        if (restoration.jsGapPct !== null) {
          const track = el('div', 'compare-restoration-track');
          const fill = el('div', `compare-restoration-fill${restoration.jsGapPct > 100 ? ' overshoot' : restoration.jsGapPct < 0 ? ' diverged' : ''}`);
          fill.style.width = `${Math.min(100, Math.max(2, Math.abs(restoration.jsGapPct))).toFixed(1)}%`;
          track.append(fill);
          rBox.append(track);
        }
        rBox.append(el('p', 'hint',
          `Donor distance after edit: JS=${fmtNum(restoration.postJs, 4)} (baseline ${fmtNum(restoration.baseJs, 4)}) · TV=${fmtNum(restoration.postTv, 4)} (baseline ${fmtNum(restoration.baseTv, 4)}).`));
        box.append(rBox);
      }

      const ls = ir.logit_shift || ir.shift || null;
      if (ls && typeof ls === 'object') {
        const kpis = el('div', 'compare-stats-row');
        for (const [label, key] of [['KL(before‖after)', 'kl_a_to_b'], ['JS Div', 'js_divergence'], ['Total Var', 'total_variation']]) {
          if (Number.isFinite(ls[key])) {
            const card = el('div', 'compare-kpi');
            card.append(el('span', '', label), el('strong', '', fmtNum(ls[key], 4)));
            kpis.append(card);
          }
        }
        if (kpis.children.length) box.append(kpis);

        if (Array.isArray(ls.top_shifts) && ls.top_shifts.length) {
          const wrap = el('div', 'table-scroll');
          const tbl = document.createElement('table');
          const thead = document.createElement('thead');
          const htr = document.createElement('tr');
          for (const h of ['Token · ID', 'Before %', 'After %', 'Δ pp', 'Δ logit']) htr.append(el('th', '', h));
          thead.append(htr);
          const tbody = document.createElement('tbody');
          for (const s of ls.top_shifts.slice(0, 12)) {
            const tr = document.createElement('tr');
            cell(tr, `${visibleToken(s.text)} · #${s.token_id ?? '?'}`);
            cell(tr, fmtPct(s.a_prob ?? s.before_prob));
            cell(tr, fmtPct(s.b_prob ?? s.after_prob));
            const dp = s.delta_prob;
            cell(tr, fmtPct(dp, true), typeof dp === 'number' ? (dp > 0 ? 'delta-pos' : dp < 0 ? 'delta-neg' : '') : '');
            cell(tr, fmtSigned(s.delta_logit, 3));
            tbody.append(tr);
          }
          tbl.append(thead, tbody);
          wrap.append(tbl);
          box.append(wrap);
        }
      }

      const det = el('details', 'options');
      det.append(el('summary', '', 'Exact intervention record (JSON)'));
      det.append(el('pre', 'detail-json', JSON.stringify(ir, null, 2)));
      box.append(det);
    }

    function computeRestorationMetrics(res, ir) {
      const toOther = ir?.shift_to_other_condition;
      const base = res?.logit_shift;
      if (!toOther || !base) return null;
      const baseJs = Number(base.js_divergence);
      const postJs = Number(toOther.js_divergence);
      const baseTv = Number(base.total_variation);
      const postTv = Number(toOther.total_variation);
      if (!Number.isFinite(baseJs) || !Number.isFinite(postJs)) return null;
      return {
        baseJs,
        postJs,
        baseTv,
        postTv,
        jsGapPct: baseJs > 1e-12 ? (1 - postJs / baseJs) * 100 : null,
        tvGapPct: Number.isFinite(baseTv) && Number.isFinite(postTv) && baseTv > 1e-12 ? (1 - postTv / baseTv) * 100 : null,
      };
    }

    function recordInterventionLedger(res) {
      const ir = res?.intervention_result;
      if (!ir) return;
      const restoration = computeRestorationMetrics(res, ir);
      const ctrl = ir.controls || {};
      const ctrlOk = ctrl.null_edit_max_abs_logit_delta === 0 && ctrl.restored_max_abs_logit_delta === 0;
      const entry = {
        index: state.interventionLedger.length + 1,
        compare_id: res.compare_id || '',
        condition_a: conditionSummaryLabel(res.condition_a, 'A'),
        condition_b: conditionSummaryLabel(res.condition_b, 'B'),
        target_condition: ir.target_condition,
        operation: ir.operation,
        layer: ir.layer,
        site: ir.site,
        token_position: ir.token_position,
        alpha: ir.alpha,
        feature_index: ir.feature_index,
        value: ir.value,
        edit_l2: ir.edit_l2,
        kl_before_after: ir.logit_shift?.kl_a_to_b ?? null,
        js_gap_closed_pct: restoration?.jsGapPct ?? null,
        tv_gap_closed_pct: restoration?.tvGapPct ?? null,
        controls_ok: ctrlOk,
        generated_text: ir.generated_text || '',
      };
      state.interventionLedger.push(entry);
      if (state.interventionLedger.length > 100) state.interventionLedger.shift();
    }

    function renderInterventionLedger() {
      const wrap = $('compare-ledger-wrap');
      const body = $('compare-ledger-body');
      if (!wrap || !body) return;
      if (!state.interventionLedger.length) {
        wrap.hidden = true;
        return;
      }
      wrap.hidden = false;
      body.replaceChildren();
      for (const row of [...state.interventionLedger].reverse()) {
        const tr = document.createElement('tr');
        cell(tr, String(row.index));
        cell(tr, String(row.target_condition || '?').toUpperCase());
        cell(tr, row.operation || '?');
        cell(tr, `L${row.layer} · ${row.site} · p${row.token_position}`);
        const paramTxt = row.operation === 'patch_from_other'
          ? `α=${fmtNum(row.alpha, 2)}`
          : row.feature_index !== undefined ? `#${row.feature_index}=${fmtNum(row.value, 3)}` : '—';
        cell(tr, paramTxt);
        cell(tr, fmtNum(row.edit_l2, 3));
        cell(tr, fmtNum(row.kl_before_after, 4));
        const gapClass = typeof row.js_gap_closed_pct === 'number'
          ? (row.js_gap_closed_pct > 0 ? 'delta-pos' : row.js_gap_closed_pct < 0 ? 'delta-neg' : '') : '';
        cell(tr, row.js_gap_closed_pct !== null ? `${fmtSigned(row.js_gap_closed_pct, 3)}%` : '—', gapClass);
        cell(tr, row.controls_ok ? '0 / 0 ✓' : 'Check', row.controls_ok ? 'delta-pos' : 'delta-neg');
        const outTd = cell(tr, row.generated_text || '—', 'compare-ledger-output');
        outTd.title = row.generated_text || '';
        const actTd = document.createElement('td');
        const loadBtn = el('button', 'quiet', 'Load');
        loadBtn.type = 'button';
        loadBtn.title = 'Load these intervention parameters into the form';
        loadBtn.addEventListener('click', () => {
          if ($('compare-int-target')) $('compare-int-target').value = row.target_condition || 'b';
          if ($('compare-int-op')) $('compare-int-op').value = row.operation || 'patch_from_other';
          if ($('compare-int-layer')) $('compare-int-layer').value = String(row.layer ?? 0);
          if ($('compare-int-site')) $('compare-int-site').value = row.site || 'block';
          if ($('compare-int-pos')) $('compare-int-pos').value = String(row.token_position ?? 0);
          if (row.alpha !== undefined && $('compare-int-alpha')) $('compare-int-alpha').value = String(row.alpha);
          if (row.feature_index !== undefined && $('compare-int-feature')) $('compare-int-feature').value = String(row.feature_index);
          if (row.value !== undefined && $('compare-int-value')) $('compare-int-value').value = String(row.value);
          syncInterventionFields();
        });
        actTd.append(loadBtn);
        tr.append(actTd);
        body.append(tr);
      }
    }

    function exportLedgerCsv() {
      if (!state.interventionLedger.length) return;
      const cols = ['index', 'compare_id', 'condition_a', 'condition_b', 'target_condition', 'operation',
        'layer', 'site', 'token_position', 'alpha', 'feature_index', 'value', 'edit_l2',
        'kl_before_after', 'js_gap_closed_pct', 'tv_gap_closed_pct', 'controls_ok', 'generated_text'];
      const esc = (v) => {
        const s = v === null || v === undefined ? '' : String(v);
        const safe = /^[=+\-@\t\r]/.test(s) ? "'" + s : s;
        return /[",\n\r]/.test(safe) ? `"${safe.replace(/"/g, '""')}"` : safe;
      };
      const lines = [cols.join(',')];
      for (const row of state.interventionLedger) {
        lines.push(cols.map((c) => esc(row[c])).join(','));
      }
      const blob = new Blob([lines.join('\n') + '\n'], { type: 'text/csv;charset=utf-8' });
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url;
      link.download = `looking-glass-intervention-ledger-${Date.now()}.csv`;
      link.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    }

    function exportCompareJson() {
      if (!state.compareResult) return;
      const blob = new Blob([JSON.stringify(state.compareResult, null, 2)], { type: 'application/json' });
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url;
      link.download = `looking-glass-compare-${state.compareResult.compare_id || 'result'}.json`;
      link.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    }

    /* ====================================================================
       5. Event Wiring
       ==================================================================== */

    function bindEvents() {
      // HF Research section toggle & tabs
      $('hf-research-options')?.addEventListener('toggle', () => {
        if ($('hf-research-options').open && !state.presetsLoaded) refreshPresets();
      });
      $('hf-refresh-presets')?.addEventListener('click', () => refreshPresets());

      for (const tab of ['models', 'adapters', 'datasets']) {
        $(`hf-tab-${tab}`)?.addEventListener('click', () => {
          state.hfTab = tab;
          for (const t of ['models', 'adapters', 'datasets']) {
            $(`hf-tab-${t}`)?.setAttribute('aria-pressed', String(t === tab));
          }
          renderPresetList();
        });
      }

      $('hf-custom-fetch-btn')?.addEventListener('click', () => {
        runHfFetch({
          repo_id: $('hf-custom-repo')?.value,
          repo_type: $('hf-custom-type')?.value || 'model',
          subfolder: $('hf-custom-subfolder')?.value,
          revision: $('hf-custom-revision')?.value,
        });
      });

      // LoRA Adapters section
      $('adapters-options')?.addEventListener('toggle', () => {
        if ($('adapters-options').open) refreshAdapters();
      });
      $('adapter-refresh-btn')?.addEventListener('click', () => refreshAdapters());
      $('adapter-deactivate-btn')?.addEventListener('click', () => activateAdapter(null, 1.0));
      $('adapter-load-btn')?.addEventListener('click', () => {
        loadAdapter({
          path_or_repo: $('adapter-load-path')?.value,
          subfolder: $('adapter-load-subfolder')?.value,
          label: $('adapter-load-label')?.value,
          scale: $('adapter-load-scale')?.value,
        });
      });

      // Dataset Picker in Query dock
      $('hf-dataset-picker')?.addEventListener('toggle', () => {
        if ($('hf-dataset-picker').open && !state.presetsLoaded) refreshPresets();
      });
      $('hf-dataset-preset')?.addEventListener('change', () => {
        const val = $('hf-dataset-preset').value;
        if (val !== '') {
          applySelectedDatasetPreset(Number(val));
          state.datasetOffset = 0;
          loadDatasetItems(0);
        }
      });
      $('hf-dataset-load-btn')?.addEventListener('click', () => loadDatasetItems(0));
      $('hf-dataset-query')?.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') { e.preventDefault(); loadDatasetItems(0); }
      });
      $('hf-dataset-prev')?.addEventListener('click', () => loadDatasetItems(Math.max(0, state.datasetOffset - DATASET_LIMIT)));
      $('hf-dataset-next')?.addEventListener('click', () => loadDatasetItems(state.datasetOffset + DATASET_LIMIT));

      // Side-by-Side Compare View controls
      $('compare-a-kind')?.addEventListener('change', () => syncConditionFields('a'));
      $('compare-b-kind')?.addEventListener('change', () => syncConditionFields('b'));
      for (const side of ['a', 'b']) {
        $(`compare-${side}-recipe-add`)?.addEventListener('click', () => {
          const adapters = state.adaptersState.adapters || [];
          if (!adapters.length || state.recipes[side].length >= 8) return;
          const pick = adapters[state.recipes[side].length % adapters.length];
          state.recipes[side].push({ adapter_id: pick.adapter_id, scale: 1.0, rank_slice: '' });
          renderRecipeRows(side);
        });
      }
      $('compare-swap-btn')?.addEventListener('click', swapConditions);
      $('compare-copy-prompt')?.addEventListener('click', () => {
        const q = bridge.getPromptText();
        if (q && $('compare-prompt')) $('compare-prompt').value = q;
      });
      $('compare-open-adapters')?.addEventListener('click', () => {
        bridge.openAdaptersDrawer();
        refreshAdapters();
        if (!state.presetsLoaded) refreshPresets();
      });
      $('compare-run-btn')?.addEventListener('click', () => runCompare(false));
      $('compare-export-btn')?.addEventListener('click', exportCompareJson);
      $('compare-metric')?.addEventListener('change', () => {
        state.metric = $('compare-metric').value || 'l2_diff';
        if (state.compareResult) {
          renderDepthSummary(state.compareResult);
          renderHeatmap(state.compareResult);
          renderPropagationMatrix(state.compareResult);
          renderDepthCurves(state.compareResult);
          renderPerPositionStrip(state.compareResult);
        }
      });
      for (const [mode, id] of [['heatmap', 'compare-viz-heatmap'], ['propagation', 'compare-viz-propagation'], ['curves', 'compare-viz-curves']]) {
        $(id)?.addEventListener('click', () => {
          state.vizMode = mode;
          updateVizPanelsVisibility();
          if (state.compareResult) {
            if (mode === 'heatmap') renderHeatmap(state.compareResult);
            else if (mode === 'propagation') renderPropagationMatrix(state.compareResult);
            else renderDepthCurves(state.compareResult);
          }
        });
      }
      $('compare-prop-site')?.addEventListener('change', () => {
        state.propSite = $('compare-prop-site').value || 'block';
        if (state.compareResult) renderPropagationMatrix(state.compareResult);
      });
      for (const [axis, id] of [['prob', 'compare-shift-axis-prob'], ['logit', 'compare-shift-axis-logit']]) {
        $(id)?.addEventListener('click', () => {
          state.shiftAxis = axis;
          $('compare-shift-axis-prob')?.setAttribute('aria-pressed', String(axis === 'prob'));
          $('compare-shift-axis-logit')?.setAttribute('aria-pressed', String(axis === 'logit'));
          if (state.compareResult) renderTornadoChart(state.compareResult.logit_shift?.top_shifts || []);
        });
      }
      $('compare-ledger-csv')?.addEventListener('click', exportLedgerCsv);
      $('compare-ledger-clear')?.addEventListener('click', () => {
        state.interventionLedger = [];
        renderInterventionLedger();
      });
      $('compare-detail-prev')?.addEventListener('click', () => loadCompareDetail(Math.max(0, state.detailOffset - DETAIL_LIMIT)));
      $('compare-detail-next')?.addEventListener('click', () => loadCompareDetail(state.detailOffset + DETAIL_LIMIT));

      $('compare-int-op')?.addEventListener('change', syncInterventionFields);
      $('compare-intervention-run')?.addEventListener('click', () => runCompare(true));

      // Observatory workspace tabs
      for (const tab of ['diff', 'lens', 'sweep', 'spectral', 'triad', 'superposition', 'batch']) {
        $(`obs-tab-${tab}`)?.addEventListener('click', () => setObsTab(tab));
      }

      const tmpRecipe = state.recipes.a;
      state.recipes.a = state.recipes.b;
      state.recipes.b = tmpRecipe;
      syncConditionFields('a');
      syncConditionFields('b');
      syncInterventionFields();
      syncDisabled();
    }

    bindEvents();

    if (global.MLGDistill && typeof global.MLGDistill.create === 'function') {
      distillApi = global.MLGDistill.create({
        api: bridge.api,
        runExclusive: bridge.runExclusive,
        getState: () => state,
        getModelDepth: () => state.modelDepth,
        readCondition,
        parseRankSlice,
        conditionSummaryLabel,
        applyQuickRecipe,
        setObsTab,
        runCompare,
        helpers: { el, cell, fmtNum, fmtSigned, fmtPct, fmtBytes, visibleToken, rampColor, inkOn, setBanner },
      });
    }

    return {
      setBusy(busy) {
        state.busy = !!busy;
        syncDisabled();
        distillApi?.setBusy?.(busy);
      },
      setModel(modelInfo) {
        state.modelDepth = Array.isArray(modelInfo?.layers) ? modelInfo.layers.length : null;
        state.adaptersState.base_loaded = !!modelInfo && modelInfo.state !== 'quarantined';
        state.adaptersState.base_family = modelInfo?.family || null;
        state.adaptersState.base_path = modelInfo?.path || null;
        renderAdapters();
        if (modelInfo) refreshAdapters();
        else {
          state.adaptersState.adapters = [];
          state.adaptersState.active_adapter_id = null;
          renderAdapters();
          syncConditionAdapterSelects();
          updateTopbarAdapterBadge();
          distillApi?.onAdaptersChanged?.();
        }
      },
      setActive(active) {
        state.active = !!active;
        if (active) {
          if (!state.presetsLoaded && !state.presetsPending) refreshPresets();
          refreshAdapters();
          const cmpPrompt = $('compare-prompt');
          if (cmpPrompt && !cmpPrompt.value.trim()) {
            const q = bridge.getPromptText();
            if (q && q.trim()) cmpPrompt.value = q;
          }
        }
      },
      refreshPresets,
      refreshAdapters,
    };
  }

  global.MLGCompare = { create };
})(typeof window !== 'undefined' ? window : globalThis);
