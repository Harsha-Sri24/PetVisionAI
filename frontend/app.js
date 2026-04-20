/**
 * PetVision AI — Frontend Application
 * Client-side logic for veterinary health visualization dashboard.
 */

// ============================================================
// State
// ============================================================
const state = {
    currentTab: 'generate',
    promptView: 'structured',   // 'structured' | 'naive'
    lastGenerateData: null,
    lastCompareData: null,
    isLoading: false,
};

// ============================================================
// DOM References
// ============================================================
const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => document.querySelectorAll(sel);

const dom = {
    // Sidebar controls
    animal:      $('#animal-select'),
    breed:       $('#breed-select'),
    condition:   $('#condition-select'),
    environment: $('#environment-select'),
    severity:    $('#severity-select'),
    severityGroup: $('#severity-group'),

    hfToken:     $('#hf-token'),

    // Buttons
    btnGenerate: $('#btn-generate'),
    btnCompare:  $('#btn-compare'),

    // Tabs
    tabs:        $$('.tab'),
    tabContents: $$('.tab-content'),

    // Prompt preview
    promptText:  $('#prompt-preview-text'),
    promptWordCount: $('#prompt-word-count'),
    promptTypeBadge: $('#prompt-type-badge'),
    toggleStructured: $('#toggle-structured'),
    toggleNaive: $('#toggle-naive'),

    // Gallery
    gallery:     $('#image-gallery'),
    galleryCount: $('#gallery-count'),

    // Generation info
    generationInfo: $('#generation-info'),
    infoGrid:    $('#info-grid'),

    // Compare
    comparisonContainer: $('#comparison-container'),

    // Evaluation
    evalContainer: $('#eval-container'),

    // Status
    statusIndicator: $('#status-indicator'),

    // Loading
    loadingOverlay: $('#loading-overlay'),
    loadingTitle: $('#loading-title'),
    loadingSubtitle: $('#loading-subtitle'),
    loadingBar: $('#loading-bar'),
    loadingPercentage: $('#loading-percentage'),

    // Lightbox
    lightbox:    $('#lightbox'),
    lightboxImage: $('#lightbox-image'),
    lightboxCaption: $('#lightbox-caption'),
    lightboxClose: $('#lightbox-close'),

    // Mobile
    mobileMenuBtn: $('#mobile-menu-btn'),
    sidebar:     $('#sidebar'),
};

// ============================================================
// Severity labels
// ============================================================
const SEVERITY_LABELS = {
    1: 'Very Mild',
    2: 'Mild',
    3: 'Moderate',
    4: 'Notable',
    5: 'Severe',
};

// ============================================================
// Initialization
// ============================================================
document.addEventListener('DOMContentLoaded', () => {
    initEventListeners();
    updatePromptPreview();
});

function initEventListeners() {
    // Sidebar controls → live prompt preview
    const inputs = [dom.animal, dom.breed, dom.condition, dom.environment, dom.severity];
    inputs.forEach(el => {
        if (el) el.addEventListener('input', debounce(updatePromptPreview, 300));
    });

    // Severity and condition interaction
    if (dom.condition) {
        dom.condition.addEventListener('change', () => {
            const isHealthy = dom.condition.value === 'healthy';
            if (dom.severityGroup) {
                dom.severityGroup.style.opacity = isHealthy ? '0.4' : '1';
                dom.severityGroup.style.pointerEvents = isHealthy ? 'none' : 'auto';
            }
            if (dom.severity && isHealthy) {
                dom.severity.value = 'moderate';
            }
            updatePromptPreview();
        });
    }



    // Prompt toggle
    if (dom.toggleStructured) {
        dom.toggleStructured.addEventListener('click', () => setPromptView('structured'));
    }
    if (dom.toggleNaive) {
        dom.toggleNaive.addEventListener('click', () => setPromptView('naive'));
    }

    // Action buttons
    if (dom.btnGenerate) dom.btnGenerate.addEventListener('click', handleGenerate);
    if (dom.btnCompare) dom.btnCompare.addEventListener('click', handleCompare);

    // Tabs
    dom.tabs.forEach(tab => {
        tab.addEventListener('click', () => switchTab(tab.dataset.tab));
    });

    // Lightbox
    if (dom.lightboxClose) dom.lightboxClose.addEventListener('click', closeLightbox);
    if (dom.lightbox) dom.lightbox.addEventListener('click', (e) => {
        if (e.target === dom.lightbox) closeLightbox();
    });

    // Mobile menu
    if (dom.mobileMenuBtn) {
        dom.mobileMenuBtn.addEventListener('click', () => {
            dom.sidebar.classList.toggle('open');
        });
    }

    // ESC key closes lightbox
    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape') closeLightbox();
    });
}

// ============================================================
// Tab Switching
// ============================================================
function switchTab(tabName) {
    state.currentTab = tabName;

    dom.tabs.forEach(t => t.classList.toggle('active', t.dataset.tab === tabName));
    dom.tabContents.forEach(c => {
        c.classList.toggle('active', c.id === `content-${tabName}`);
    });
}

// ============================================================
// Prompt Preview
// ============================================================
function setPromptView(view) {
    state.promptView = view;
    dom.toggleStructured.classList.toggle('active', view === 'structured');
    dom.toggleNaive.classList.toggle('active', view === 'naive');
    updatePromptPreview();
}

async function updatePromptPreview() {
    const data = getFormData();

    try {
        const res = await fetch('/api/preview-prompt', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(data),
        });

        const json = await res.json();
        if (json.status === 'ok') {
            const d = json.data;
            const isStructured = state.promptView === 'structured';
            const text = isStructured ? d.structured_prompt : d.naive_prompt;
            const wordCount = isStructured ? d.prompt_word_count : d.naive_word_count;

            dom.promptText.textContent = text;
            dom.promptText.classList.toggle('naive', !isStructured);
            dom.promptWordCount.textContent = `${wordCount} words`;
            dom.promptTypeBadge.textContent = isStructured ? 'Structured' : 'Naive';
        }
    } catch (err) {
        dom.promptText.textContent = 'Unable to preview prompt — server may not be running.';
    }
}

// ============================================================
// Generate
// ============================================================
async function handleGenerate() {
    if (state.isLoading) return;

    const data = getFormData();
    showLoading('Generating Images...', 'Building structured prompt and running Stable Diffusion');
    setStatus('processing', 'Generating...');

    try {
        const res = await fetch('/api/generate', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(data),
        });

        const json = await res.json();

        if (json.status === 'ok') {
            state.lastGenerateData = json.data;
            renderGallery(json.data);
            renderGenerationInfo(json.data);
            renderEvaluation(json.data.evaluation);
            setStatus('ready', 'Complete');
            switchTab('generate');
        } else {
            throw new Error(json.message || 'Generation failed');
        }
    } catch (err) {
        setStatus('error', 'Error');
        alert(`Generation failed: ${err.message}`);
    } finally {
        hideLoading();
    }
}

// ============================================================
// Compare
// ============================================================
async function handleCompare() {
    if (state.isLoading) return;

    const data = getFormData();
    showLoading('Comparing Prompts...', 'Generating with naive and structured prompts side-by-side');
    setStatus('processing', 'Comparing...');

    try {
        const res = await fetch('/api/compare', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(data),
        });

        const json = await res.json();

        if (json.status === 'ok') {
            state.lastCompareData = json.data;
            renderComparison(json.data);
            renderEvaluation(json.data.evaluation);
            setStatus('ready', 'Complete');
            switchTab('compare');
        } else {
            throw new Error(json.message || 'Comparison failed');
        }
    } catch (err) {
        setStatus('error', 'Error');
        alert(`Comparison failed: ${err.message}`);
    } finally {
        hideLoading();
    }
}

// ============================================================
// Render: Gallery
// ============================================================
function renderGallery(data) {
    const images = data.images || [];
    dom.galleryCount.textContent = `${images.length} image${images.length !== 1 ? 's' : ''}`;

    if (images.length === 0) {
        dom.gallery.innerHTML = `
            <div class="gallery-placeholder">
                <p>No images were generated. Check your API token.</p>
            </div>`;
        return;
    }

    dom.gallery.innerHTML = `<div class="gallery-grid">${
        images.map((img, i) => `
            <div class="gallery-item" onclick="openLightbox('${img.url}', 'Image ${i + 1} — ${Math.round(img.generation_time_ms)}ms')">
                <img src="${img.url}" alt="Generated veterinary image ${i + 1}" loading="lazy">
                ${img.is_demo ? '<span class="demo-badge">Demo</span>' : ''}
                <div class="gallery-item-overlay">
                    <div class="gallery-item-label">Image ${i + 1}</div>
                    <div class="gallery-item-time">${Math.round(img.generation_time_ms)}ms</div>
                </div>
            </div>
        `).join('')
    }</div>`;
}

// ============================================================
// Render: Generation Info
// ============================================================
function renderGenerationInfo(data) {
    dom.generationInfo.style.display = 'block';

    const gen = data.generation || {};
    const prompts = data.prompts || {};

    dom.infoGrid.innerHTML = `
        <div class="info-item">
            <div class="info-item-label">Model</div>
            <div class="info-item-value accent">${gen.model_used || 'N/A'}</div>
        </div>
        <div class="info-item">
            <div class="info-item-label">Total Time</div>
            <div class="info-item-value">${Math.round(gen.total_time_ms || 0)}ms</div>
        </div>
        <div class="info-item">
            <div class="info-item-label">Images</div>
            <div class="info-item-value">${gen.image_count || 0}</div>
        </div>
        <div class="info-item">
            <div class="info-item-label">Status</div>
            <div class="info-item-value ${gen.is_demo ? 'text-amber' : 'text-teal'}">${gen.is_demo ? 'Demo' : 'Live'}</div>
        </div>
        <div class="info-item">
            <div class="info-item-label">Source</div>
            <div class="info-item-value accent" style="text-transform: capitalize;">${gen.source || 'Unknown'}</div>
        </div>
    `;
}

// ============================================================
// Render: Comparison
// ============================================================
function renderComparison(data) {
    const naive = data.naive || {};
    const structured = data.structured || {};
    const comparison = data.comparison || {};

    dom.comparisonContainer.innerHTML = `
        <div class="comparison-layout">
            <!-- Naive Column -->
            <div class="compare-column naive">
                <div class="compare-column-header">
                    <div class="compare-column-title">
                        <span>⚠️</span> Naive Prompt
                    </div>
                    <span class="card-badge text-amber">${Math.round(naive.total_time_ms || 0)}ms</span>
                </div>
                <div class="compare-column-body">
                    <div class="compare-prompt-text">${naive.prompt || 'N/A'}</div>
                    <div class="compare-images">
                        ${(naive.images || []).map((img, i) => `
                            <div class="compare-image" onclick="openLightbox('${img.url}', 'Naive Image ${i + 1}')">
                                <img src="${img.url}" alt="Naive image ${i + 1}" loading="lazy">
                            </div>
                        `).join('')}
                    </div>
                </div>
            </div>

            <!-- Structured Column -->
            <div class="compare-column structured">
                <div class="compare-column-header">
                    <div class="compare-column-title">
                        <span>✅</span> Structured Prompt
                    </div>
                    <span class="card-badge text-cyan">${Math.round(structured.total_time_ms || 0)}ms</span>
                </div>
                <div class="compare-column-body">
                    <div class="compare-prompt-text">${structured.prompt || 'N/A'}</div>
                    <div class="compare-images">
                        ${(structured.images || []).map((img, i) => `
                            <div class="compare-image" onclick="openLightbox('${img.url}', 'Structured Image ${i + 1}')">
                                <img src="${img.url}" alt="Structured image ${i + 1}" loading="lazy">
                            </div>
                        `).join('')}
                    </div>
                </div>
            </div>
        </div>

        <!-- Comparison Stats -->
        ${comparison ? renderComparisonStats(comparison) : ''}
    `;
}

function renderComparisonStats(comparison) {
    const naive = comparison.naive || {};
    const structured = comparison.structured || {};
    const improvement = comparison.improvement || {};

    return `
        <div class="comparison-stats">
            <div class="comparison-stats-title">📊 Comparison Metrics</div>

            <div class="stat-row">
                <span class="stat-label">Prompt Word Count</span>
                <div class="stat-values">
                    <span class="stat-naive">${naive.word_count || 0} words</span>
                    <span class="stat-arrow">→</span>
                    <span class="stat-structured">${structured.word_count || 0} words</span>
                </div>
            </div>

            <div class="stat-row">
                <span class="stat-label">Alignment Score</span>
                <div class="stat-values">
                    <span class="stat-naive">${naive.alignment_score || 0}%</span>
                    <span class="stat-arrow">→</span>
                    <span class="stat-structured">${structured.alignment_score || 0}%</span>
                </div>
            </div>

            <div class="stat-row">
                <span class="stat-label">Alignment Gain</span>
                <div class="stat-values">
                    <span class="stat-structured">+${improvement.alignment_gain || 0}%</span>
                </div>
            </div>

            <div class="stat-row">
                <span class="stat-label">Realism</span>
                <div class="stat-values">
                    <span class="stat-structured" style="min-width:auto;text-align:left;">${improvement.realism || 'N/A'}</span>
                </div>
            </div>

            <div class="stat-row">
                <span class="stat-label">Condition Visibility</span>
                <div class="stat-values">
                    <span class="stat-structured" style="min-width:auto;text-align:left;">${improvement.condition_visibility || 'N/A'}</span>
                </div>
            </div>
        </div>
    `;
}

// ============================================================
// Render: Evaluation Dashboard
// ============================================================
function renderEvaluation(evaluation) {
    if (!evaluation) return;

    const circumference = 2 * Math.PI * 42; // radius=42

    dom.evalContainer.innerHTML = `
        <div class="eval-grid">
            <!-- Overall Score -->
            <div class="eval-card overall-score-card">
                ${renderScoreRing(evaluation.overall_score, 'cyan', circumference, 56)}
                <div class="eval-card-title">Overall Score</div>
                <div class="eval-card-desc">Weighted average of all metrics</div>
            </div>

            <!-- Prompt Alignment -->
            <div class="eval-card">
                ${renderScoreRing(evaluation.prompt_alignment, 'cyan', circumference)}
                <div class="eval-card-title">Prompt Alignment</div>
                <div class="eval-card-desc">How well the prompt captures your input</div>
            </div>

            <!-- Consistency -->
            <div class="eval-card">
                ${renderScoreRing(evaluation.consistency, 'teal', circumference)}
                <div class="eval-card-title">Consistency</div>
                <div class="eval-card-desc">Uniformity across generated images</div>
            </div>

            <!-- Diversity -->
            <div class="eval-card">
                ${renderScoreRing(evaluation.diversity, 'purple', circumference)}
                <div class="eval-card-title">Diversity</div>
                <div class="eval-card-desc">Variation in the generated set</div>
            </div>

            <!-- Visual Quality -->
            <div class="eval-card">
                ${renderScoreRing(evaluation.visual_quality, 'amber', circumference)}
                <div class="eval-card-title">Visual Quality</div>
                <div class="eval-card-desc">Detail, resolution, and prompt depth</div>
            </div>
        </div>

        <!-- Failure Analysis -->
        ${renderFailureAnalysis(evaluation.failure_analysis)}
    `;

    // Animate score rings after render
    requestAnimationFrame(() => {
        setTimeout(() => animateScoreRings(), 100);
    });
}

function renderScoreRing(score, colorClass, circumference, radius) {
    const r = radius || 42;
    const c = 2 * Math.PI * r;
    const offset = c - (score / 100) * c;

    return `
        <div class="score-ring" ${radius ? `style="width:130px;height:130px;"` : ''}>
            <svg viewBox="0 0 ${(r + 8) * 2} ${(r + 8) * 2}">
                <circle class="score-ring-bg" cx="${r + 8}" cy="${r + 8}" r="${r}"/>
                <circle class="score-ring-fill ${colorClass}"
                    cx="${r + 8}" cy="${r + 8}" r="${r}"
                    stroke-dasharray="${c}"
                    stroke-dashoffset="${c}"
                    data-target-offset="${offset}"/>
            </svg>
            <div class="score-value" ${radius ? 'style="font-size:2rem;"' : ''}>${Math.round(score)}</div>
        </div>
    `;
}

function animateScoreRings() {
    $$('.score-ring-fill').forEach(circle => {
        const targetOffset = circle.getAttribute('data-target-offset');
        circle.style.strokeDashoffset = targetOffset;
    });
}

function renderFailureAnalysis(failures) {
    if (!failures || failures.length === 0) return '';

    return `
        <div class="failure-card">
            <div class="failure-card-header">
                <div class="failure-card-title">⚠️ Failure Analysis</div>
            </div>
            <div class="failure-list">
                ${failures.map(f => `
                    <div class="failure-item severity-${f.severity}">
                        <div class="failure-issue">
                            ${f.issue}
                            <span class="failure-severity-tag ${f.severity}">${f.severity}</span>
                        </div>
                        <div class="failure-explanation">${f.explanation}</div>
                        <div class="failure-improvement">${f.improvement}</div>
                    </div>
                `).join('')}
            </div>
        </div>
    `;
}

// ============================================================
// Lightbox
// ============================================================
function openLightbox(src, caption) {
    dom.lightboxImage.src = src;
    dom.lightboxCaption.textContent = caption || '';
    dom.lightbox.classList.add('active');
}

function closeLightbox() {
    dom.lightbox.classList.remove('active');
    dom.lightboxImage.src = '';
}

// ============================================================
// Progress Polling
// ============================================================
let progressInterval = null;

function startProgressPolling() {
    stopProgressPolling();
    if (dom.loadingBar) dom.loadingBar.style.width = '5%';
    if (dom.loadingPercentage) dom.loadingPercentage.textContent = '0%';
    
    progressInterval = setInterval(async () => {
        try {
            // Add cache-buster to ensure we get fresh data
            const resp = await fetch(`/api/progress?t=${Date.now()}`);
            const data = await resp.json();
            
            if (data && data.status === 'processing') {
                const p = Math.max(5, data.percentage); // Ensure bar is always at least 5% visible
                if (dom.loadingBar) dom.loadingBar.style.width = `${p}%`;
                if (dom.loadingPercentage) dom.loadingPercentage.textContent = `${data.percentage}%`;
                if (data.message && dom.loadingSubtitle) {
                    dom.loadingSubtitle.textContent = data.message;
                }
            }
        } catch (e) {
            console.error('Progress polling error:', e);
        }
    }, 500);
}

function stopProgressPolling() {
    if (progressInterval) {
        clearInterval(progressInterval);
        progressInterval = null;
    }
}

// ============================================================
// Loading UI
// ============================================================
function showLoading(title, subtitle) {
    state.isLoading = true;
    dom.loadingTitle.textContent = title || 'Processing...';
    dom.loadingSubtitle.textContent = subtitle || '';
    dom.loadingOverlay.classList.add('active');
    dom.btnGenerate.disabled = true;
    dom.btnCompare.disabled = true;
    startProgressPolling();
}

function hideLoading() {
    state.isLoading = false;
    dom.loadingOverlay.classList.remove('active');
    dom.btnGenerate.disabled = false;
    dom.btnCompare.disabled = false;
    stopProgressPolling();
}

// ============================================================
// Status
// ============================================================
function setStatus(type, text) {
    const indicator = dom.statusIndicator;
    indicator.className = 'status-indicator';
    if (type === 'processing') indicator.classList.add('processing');
    if (type === 'error') indicator.classList.add('error');
    indicator.querySelector('.status-text').textContent = text;
}

// ============================================================
// Helpers
// ============================================================
function getFormData() {
    return {
        animal: dom.animal ? dom.animal.value : 'dog',
        breed: dom.breed ? dom.breed.value : '',
        condition: dom.condition ? dom.condition.value : 'injured_limb',
        environment: dom.environment ? dom.environment.value : 'veterinary clinic',
        severity: dom.severity ? dom.severity.value : 'moderate',
        num_images: 1,
        hf_token: dom.hfToken ? dom.hfToken.value : '',
    };
}

function debounce(fn, delay) {
    let timer;
    return (...args) => {
        clearTimeout(timer);
        timer = setTimeout(() => fn(...args), delay);
    };
}

// Expose lightbox to inline handlers
window.openLightbox = openLightbox;
