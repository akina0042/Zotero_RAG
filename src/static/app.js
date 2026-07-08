// Zotero RAG Web UI JS Logic

document.addEventListener('DOMContentLoaded', () => {
  // --- DOM要素の取得 ---
  const queryInput = document.getElementById('query-input');
  const btnSearch = document.getElementById('btn-search');
  const toggleSearch = document.getElementById('mode-search');
  const toggleChat = document.getElementById('mode-chat');
  const perPaperCheckbox = document.getElementById('per-paper-checkbox');
  const topKSelect = document.getElementById('top-k-select');
  const btnSync = document.getElementById('btn-sync');
  
  const loader = document.getElementById('loader');
  const loaderText = document.getElementById('loader-text');
  const aiResponseBox = document.getElementById('ai-response-box');
  const aiResponseText = document.getElementById('ai-response-text');
  const resultsTitle = document.getElementById('results-title');
  const resultsList = document.getElementById('results-list');
  
  const syncStatus = document.getElementById('sync-status');
  const syncProgressContainer = document.getElementById('sync-progress-container');
  const syncProgressBar = document.getElementById('sync-progress-bar');

  // --- 状態の初期化 ---
  let activeMode = 'chat'; // 'search' or 'chat'
  let isSyncing = false;
  let syncIntervalId = null;

  // --- モード切替トグルの設定 ---
  toggleSearch.addEventListener('click', () => {
    activeMode = 'search';
    toggleSearch.classList.add('active');
    toggleChat.classList.remove('active');
    btnSearch.textContent = 'Search';
    queryInput.placeholder = 'Search scientific papers... (Cmd+Enter to send)';
  });

  toggleChat.addEventListener('click', () => {
    activeMode = 'chat';
    toggleChat.classList.add('active');
    toggleSearch.classList.remove('active');
    btnSearch.textContent = 'Ask AI';
    queryInput.placeholder = 'Ask AI about your papers... (Cmd+Enter to send)';
  });

  // textareaの自動高さ調整
  queryInput.addEventListener('input', () => {
    queryInput.style.height = 'auto';
    queryInput.style.height = `${Math.min(queryInput.scrollHeight, 180)}px`;
  });

  // Cmd+Enter または Ctrl+Enter で送信（通常のEnterは改行）
  queryInput.addEventListener('keydown', (e) => {
    // IME変換中のEnterは誤送信防止のため無視
    if (e.isComposing) return;

    if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) {
      e.preventDefault(); // 改行の挿入を防ぐ
      executeAction();
    }
  });

  btnSearch.addEventListener('click', executeAction);

  // --- 検索/チャット実行 ---
  async function executeAction() {
    const query = queryInput.value.trim();
    if (!query) return;

    // UI初期化
    aiResponseBox.classList.remove('active');
    resultsTitle.classList.remove('active');
    resultsList.innerHTML = '';
    loader.classList.add('active');

    const k = parseInt(topKSelect.value, 10);
    const allChunks = !perPaperCheckbox.checked;

    if (activeMode === 'search') {
      loaderText.textContent = 'Searching relevant papers from index...';
      try {
        const response = await fetch('/api/search', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ query, k, all_chunks: allChunks })
        });
        
        if (!response.ok) {
          throw new Error(`Search failed: ${response.statusText}`);
        }
        
        const hits = await response.json();
        loader.classList.remove('active');
        renderSearchResults(hits);
      } catch (err) {
        loader.classList.remove('active');
        alert(`エラーが発生しました: ${err.message}`);
      }
    } else {
      loaderText.textContent = 'AI is reading papers and thinking...';
      try {
        const response = await fetch('/api/chat', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ query, k, all_chunks: allChunks })
        });

        if (!response.ok) {
          throw new Error(`RAG request failed: ${response.statusText}`);
        }

        const data = await response.json();
        loader.classList.remove('active');
        renderRAGResponse(data);
      } catch (err) {
        loader.classList.remove('active');
        alert(`エラーが発生しました: ${err.message}`);
      }
    }
  }

  // --- 検索結果の描画 (Search Only モード) ---
  function renderSearchResults(hits) {
    resultsTitle.textContent = `Found ${hits.length} Relevant Papers`;
    resultsTitle.classList.add('active');
    
    if (hits.length === 0) {
      resultsList.innerHTML = '<p style="color: var(--text-secondary); text-align: center; padding: 20px;">ヒットする論文がありませんでした。</p>';
      return;
    }

    hits.forEach((hit, idx) => {
      const card = createPaperCard(hit, idx + 1);
      resultsList.appendChild(card);
    });
  }

  // --- RAG回答の描画 (AI Chat モード) ---
  function renderRAGResponse(data) {
    aiResponseBox.classList.add('active');
    
    // Markdownの簡易変換と引用リンクの置換
    let formattedAnswer = formatMarkdown(data.answer);
    formattedAnswer = replaceCitations(formattedAnswer);
    
    aiResponseText.innerHTML = formattedAnswer;
    
    resultsTitle.textContent = `Referenced Scientific Papers (${data.hits.length})`;
    resultsTitle.classList.add('active');

    if (data.hits.length === 0) {
      resultsList.innerHTML = '<p style="color: var(--text-secondary); text-align: center; padding: 20px;">参照された論文はありませんでした。</p>';
      return;
    }

    data.hits.forEach((hit, idx) => {
      const card = createPaperCard(hit, idx + 1);
      resultsList.appendChild(card);
    });
  }

  // --- 論文カードの生成 ---
  function createPaperCard(hit, index) {
    const card = document.createElement('div');
    card.className = 'paper-card';
    card.id = `paper-card-${index}`;

    // スタンドアロンPDF判定
    const isStandalone = !hit.parent_item_key;
    const viewButtonHtml = isStandalone 
      ? '<button class="btn-action" disabled title="Standalone PDF のため Zotero ディープリンクが無効です">Zotero select (N/A)</button>'
      : `<button class="btn-action primary" onclick="window.open('${hit.deep_link}', '_self')">View in Zotero</button>`;

    // スニペットから et al などの著者を擬似的に抽出、または見やすい形式に整形
    const title = hit.title || 'Unknown Title';
    const distanceText = `Cosine Dist: ${hit.distance.toFixed(4)}`;

    card.innerHTML = `
      <div class="paper-card-header">
        <div class="paper-title-area">
          <span class="paper-badge">[${index}]</span>
          <div>
            <h4 class="paper-title">${title}</h4>
            <div class="paper-metadata">${distanceText}</div>
          </div>
        </div>
      </div>
      <div class="paper-snippet">
        ${escapeHtml(hit.text)}
      </div>
      <div class="paper-card-actions">
        ${viewButtonHtml}
      </div>
    `;

    return card;
  }

  // --- Markdown簡易パース ---
  function formatMarkdown(text) {
    if (!text) return '';
    let html = text;

    // 太字: **text** -> <strong>text</strong>
    html = html.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
    
    // 改行を <p> や <br> に変換
    const paragraphs = html.split('\n\n');
    html = paragraphs.map(p => {
      const trimmed = p.trim();
      if (!trimmed) return '';
      // 箇条書き
      if (trimmed.startsWith('- ') || trimmed.startsWith('* ')) {
        const items = trimmed.split(/\n[-*] /);
        // 先頭の "- " または "* " を除去
        items[0] = items[0].replace(/^[-*] /, '');
        return `<ul>${items.map(item => `<li>${item.replace(/\n/g, '<br>')}</li>`).join('')}</ul>`;
      }
      return `<p>${trimmed.replace(/\n/g, '<br>')}</p>`;
    }).join('');

    return html;
  }

  // --- インライン引用 [1] や [1, §Introduction] のリンク置換 ---
  function replaceCitations(text) {
    // [1] や [1, §Section] を見つける正規表現
    // 例: [1], [1, §Introduction], [2, §3.1 Method]
    const regex = /\[(\d+)(?:,\s*§([^\]]+))?\]/g;
    return text.replace(regex, (match, docNum, section) => {
      const label = section ? `[${docNum}, §${section}]` : `[${docNum}]`;
      return `<a class="citation-link" onclick="scrollToCard(${docNum})">${escapeHtml(label)}</a>`;
    });
  }

  // --- HTMLエスケープ ---
  function escapeHtml(str) {
    return str
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#039;');
  }

  // --- インデックス同期 (Reindex) の実行とポーリング ---
  btnSync.addEventListener('click', async () => {
    if (isSyncing) return;
    
    const reset = confirm('インデックスを完全に作り直しますか？\n(「キャンセル」を押すと、新規論文のみを追加するインクリメンタル同期を行います)');
    
    try {
      isSyncing = true;
      btnSync.disabled = true;
      syncProgressContainer.style.display = 'block';
      syncStatus.textContent = 'Starting sync...';
      
      const response = await fetch('/api/reindex', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ reset: reset })
      });

      if (!response.ok) {
        throw new Error(`Sync trigger failed: ${response.statusText}`);
      }

      // 進捗ポーリング開始
      syncIntervalId = setInterval(pollSyncStatus, 1500);
    } catch (err) {
      isSyncing = false;
      btnSync.disabled = false;
      syncProgressContainer.style.display = 'none';
      syncStatus.textContent = 'Status: Error';
      alert(`同期の開始に失敗しました: ${err.message}`);
    }
  });

  async function pollSyncStatus() {
    try {
      const response = await fetch('/api/reindex/status');
      if (!response.ok) return;
      
      const data = await response.json();
      
      if (data.status === 'running') {
        const total = data.total || 100; // 0除算防止
        const percent = Math.min(Math.round((data.processed / total) * 100), 100);
        
        syncProgressBar.style.width = `${percent}%`;
        syncStatus.textContent = `Syncing: ${data.processed}/${data.total} chunks (${percent}%)`;
      } else if (data.status === 'success') {
        stopSyncPolling();
        syncStatus.textContent = 'Status: Sync Completed';
        alert('Zoteroインデックスの同期が完了しました！');
      } else if (data.status === 'failed') {
        stopSyncPolling();
        syncStatus.textContent = 'Status: Sync Failed';
        alert(`同期中にエラーが発生しました:\n${data.error_message}`);
      }
    } catch (err) {
      console.error('Failed to poll sync status:', err);
    }
  }

  function stopSyncPolling() {
    if (syncIntervalId) {
      clearInterval(syncIntervalId);
      syncIntervalId = null;
    }
    isSyncing = false;
    btnSync.disabled = false;
    syncProgressContainer.style.display = 'none';
  }
});

// グローバルスコープで利用するスクロール補助関数
window.scrollToCard = function(index) {
  const card = document.getElementById(`paper-card-${index}`);
  if (card) {
    card.scrollIntoView({ behavior: 'smooth', block: 'center' });
    card.style.borderColor = 'var(--accent-neon)';
    card.style.boxShadow = '0 0 20px rgba(0, 229, 255, 0.3)';
    setTimeout(() => {
      card.style.borderColor = '';
      card.style.boxShadow = '';
    }, 2000);
  }
};
