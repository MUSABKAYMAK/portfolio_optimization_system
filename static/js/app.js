// Portfolio Optimization App - JavaScript

// Global state
let state = {
    sessionId: null,
    tickers: [],
    method: 'mean_variance',
    presets: {},
    charts: {},
    stockDatabase: {},
    selectedStocks: new Set(),
    allStocks: [],
    currentCategory: null,
    selectedPreset: null,
    views: [] // Store Black-Litterman views
};

// API base URL
const API_URL = window.location.origin;

// Initialize app
document.addEventListener('DOMContentLoaded', () => {
    initializeApp();
    setupEventListeners();
    setDefaultDates();
});

// Initialize application
async function initializeApp() {
    try {
        // Load presets
        const presetResponse = await fetch(`${API_URL}/api/presets`);
        state.presets = await presetResponse.json();

        // Load stock database
        const stockResponse = await fetch(`${API_URL}/api/stocks`);
        state.stockDatabase = await stockResponse.json();

        // Flatten all stocks into a searchable array
        state.allStocks = [];
        for (const [sector, stocks] of Object.entries(state.stockDatabase)) {
            for (const [ticker, name] of Object.entries(stocks)) {
                state.allStocks.push({
                    ticker,
                    name,
                    sector,
                    searchText: `${ticker} ${name}`.toLowerCase()
                });
            }
        }

        // Render preset cards
        renderPresets();

        // Initialize category view
        renderCategories();
        setupCategorySelection();
        setupBackButton();
        setupClearButton();
        updateSelectedDisplay(); // Initialize selected display
    } catch (error) {
        showAlert('Error loading data: ' + error.message, 'error');
    }
}

// Preset icons mapping
const PRESET_ICONS = {
    "Tech Giants": "fas fa-laptop-code",
    "Mag 7": "fas fa-star",
    "Financial": "fas fa-university",
    "Healthcare": "fas fa-heartbeat",
    "Diversified": "fas fa-layer-group",
    "Growth": "fas fa-chart-line",
    "Value": "fas fa-coins",
    "Dividend": "fas fa-dollar-sign"
};

// Render presets as cards
function renderPresets() {
    const presetGrid = document.getElementById('presetGrid');
    if (!presetGrid) return;

    let html = '';

    for (const [name, tickers] of Object.entries(state.presets)) {
        const icon = PRESET_ICONS[name] || "fas fa-briefcase";
        const tickerList = tickers.slice(0, 5).join(', ') + (tickers.length > 5 ? ` +${tickers.length - 5}` : '');

        html += `
        <div class="preset-card" data-preset="${name}">
            <div class="preset-card-icon">
                <i class="${icon}"></i>
            </div>
            <div class="preset-card-content">
                <h4 class="preset-card-title">${name}</h4>
                <p class="preset-card-tickers">${tickerList}</p>
                <div class="preset-card-count">${tickers.length} assets</div>
            </div>
            <div class="preset-card-check">
                <i class="fas fa-check"></i>
            </div>
        </div>`;
    }

    presetGrid.innerHTML = html;

    // Setup preset selection
    document.querySelectorAll('.preset-card').forEach(card => {
        card.addEventListener('click', () => {
            // Remove selection from all cards
            document.querySelectorAll('.preset-card').forEach(c => c.classList.remove('selected'));
            // Add selection to clicked card
            card.classList.add('selected');
            // Store selected preset
            state.selectedPreset = card.dataset.preset;
        });
    });
}

// Category icons mapping
const CATEGORY_ICONS = {
    "Technology": "fas fa-microchip",
    "Financial Services": "fas fa-university",
    "Healthcare": "fas fa-heartbeat",
    "Consumer Discretionary": "fas fa-shopping-bag",
    "Consumer Staples": "fas fa-shopping-cart",
    "Energy": "fas fa-bolt",
    "Industrial": "fas fa-industry",
    "Materials": "fas fa-cube",
    "Real Estate": "fas fa-building",
    "Utilities": "fas fa-plug",
    "Communication Services": "fas fa-broadcast-tower",
    "ETFs": "fas fa-chart-line"
};

// Render categories
function renderCategories() {
    const categoryGrid = document.getElementById('categoryGrid');
    let html = '';

    for (const [category, stocks] of Object.entries(state.stockDatabase)) {
        const count = Object.keys(stocks).length;
        const icon = CATEGORY_ICONS[category] || "fas fa-folder";

        html += `
        <div class="category-card" data-category="${category}">
            <i class="${icon}"></i>
            <div class="category-name">${category}</div>
            <div class="category-count">${count} companies</div>
        </div>`;
    }

    categoryGrid.innerHTML = html;
}

// Setup category selection
function setupCategorySelection() {
    document.querySelectorAll('.category-card').forEach(card => {
        card.addEventListener('click', () => {
            const category = card.dataset.category;
            showCompanyView(category);
        });
    });
}

// Show company view for a category
function showCompanyView(category) {
    state.currentCategory = category;

    // Hide category view, show company view
    document.getElementById('categoryView').style.display = 'none';
    document.getElementById('companyView').style.display = 'block';

    // Update header
    document.getElementById('currentCategoryName').textContent = category;
    const count = Object.keys(state.stockDatabase[category] || {}).length;
    document.getElementById('currentCategoryCount').textContent = `${count} companies`;

    // Render companies
    renderCompanies(category);

    // Setup search for this category
    setupStockSearch();
}

// Render companies for a category
function renderCompanies(category, filter = '') {
    const companyList = document.getElementById('stockList');
    const searchLower = filter.toLowerCase();

    const stocks = state.stockDatabase[category] || {};
    const filteredStocks = Object.entries(stocks).filter(([ticker, name]) => {
        const searchText = `${ticker} ${name}`.toLowerCase();
        return searchText.includes(searchLower);
    });

    if (filteredStocks.length === 0) {
        companyList.innerHTML = '<div class="no-results">No companies found</div>';
        return;
    }

    let html = '';
    filteredStocks.forEach(([ticker, name]) => {
        const isSelected = state.selectedStocks.has(ticker);
        html += `
        <div class="company-item ${isSelected ? 'selected' : ''}" data-ticker="${ticker}">
            <input type="checkbox" ${isSelected ? 'checked' : ''} 
                onchange="toggleStock('${ticker}')">
            <span class="ticker">${ticker}</span>
            <span class="company-name">${name}</span>
        </div>`;
    });

    companyList.innerHTML = html;
}

// Setup back button
function setupBackButton() {
    document.getElementById('backToCategories').addEventListener('click', () => {
        document.getElementById('categoryView').style.display = 'block';
        document.getElementById('companyView').style.display = 'none';
        state.currentCategory = null;
        document.getElementById('stockSearch').value = '';
    });
}

// Setup clear all button
function setupClearButton() {
    document.getElementById('clearAll').addEventListener('click', () => {
        state.selectedStocks.clear();
        updateSelectedDisplay();
        if (state.currentCategory) {
            renderCompanies(state.currentCategory, document.getElementById('stockSearch').value);
        }
    });
}

// Setup stock search
function setupStockSearch() {
    const searchInput = document.getElementById('stockSearch');
    // Remove existing listeners by cloning
    const newInput = searchInput.cloneNode(true);
    searchInput.parentNode.replaceChild(newInput, searchInput);

    newInput.addEventListener('input', (e) => {
        if (state.currentCategory) {
            renderCompanies(state.currentCategory, e.target.value);
        }
    });
}

// Setup stock selection
function setupStockSelection() {
    updateSelectedDisplay();
}

// Toggle stock selection
function toggleStock(ticker) {
    if (state.selectedStocks.has(ticker)) {
        state.selectedStocks.delete(ticker);
    } else {
        state.selectedStocks.add(ticker);
    }

    // Re-render companies if in company view
    if (state.currentCategory) {
        renderCompanies(state.currentCategory, document.getElementById('stockSearch').value);
    }

    updateSelectedDisplay();
}

// Update selected stocks display
function updateSelectedDisplay() {
    const count = state.selectedStocks.size;
    document.getElementById('selectedCount').textContent = count;

    const tagsContainer = document.getElementById('selectedTags');
    const clearBtn = document.getElementById('clearAll');
    tagsContainer.innerHTML = '';

    if (count > 0) {
        clearBtn.style.display = 'block';
        state.selectedStocks.forEach(ticker => {
            const stock = state.allStocks.find(s => s.ticker === ticker);
            const tag = document.createElement('div');
            tag.className = 'selected-tag';
            tag.innerHTML = `
                ${ticker}
                <button class="remove-btn" onclick="removeStock('${ticker}')" title="Remove">×</button>
            `;
            tagsContainer.appendChild(tag);
        });
    } else {
        clearBtn.style.display = 'none';
    }
}

// Remove stock from selection
function removeStock(ticker) {
    state.selectedStocks.delete(ticker);

    // Re-render companies if in company view
    if (state.currentCategory) {
        renderCompanies(state.currentCategory, document.getElementById('stockSearch').value);
    }

    updateSelectedDisplay();
}

// Make functions globally available for inline handlers
window.toggleStock = toggleStock;
window.removeStock = removeStock;

// Setup event listeners
function setupEventListeners() {
    // Stock method radio buttons
    document.querySelectorAll('input[name="stockMethod"]').forEach(radio => {
        radio.addEventListener('change', (e) => {
            const presetContainer = document.getElementById('presetContainer');
            const customTickers = document.getElementById('customTickers');
            const multiSelectContainer = document.getElementById('multiSelectContainer');
            const helpText = document.getElementById('helpText');

            if (e.target.value === 'preset') {
                presetContainer.style.display = 'block';
                customTickers.style.display = 'none';
                multiSelectContainer.style.display = 'none';
                helpText.textContent = 'Select a preset portfolio from the options below';
            } else if (e.target.value === 'multi') {
                presetContainer.style.display = 'none';
                customTickers.style.display = 'none';
                multiSelectContainer.style.display = 'block';
                // Reset to category view
                document.getElementById('categoryView').style.display = 'block';
                document.getElementById('companyView').style.display = 'none';
                state.currentCategory = null;
                state.selectedPreset = null;
                // Clear preset selection
                document.querySelectorAll('.preset-card').forEach(c => c.classList.remove('selected'));
                helpText.textContent = 'Browse categories and select companies to build your portfolio';
            } else {
                presetContainer.style.display = 'none';
                customTickers.style.display = 'block';
                multiSelectContainer.style.display = 'none';
                state.selectedPreset = null;
                // Clear preset selection
                document.querySelectorAll('.preset-card').forEach(c => c.classList.remove('selected'));
                helpText.textContent = 'Enter comma-separated ticker symbols';
            }
        });
    });

    // Optimization method change
    document.getElementById('optimMethod').addEventListener('change', (e) => {
        const method = e.target.value;
        const mvGroup = document.getElementById('mvObjectiveGroup');
        const blOptions = document.getElementById('blOptions');
        const rpOptions = document.getElementById('rpOptions');

        // Show/Hide sections
        mvGroup.style.display = method === 'mean_variance' ? 'block' : 'none';
        blOptions.style.display = method === 'black_litterman' ? 'block' : 'none';
        rpOptions.style.display = method === 'risk_parity' ? 'block' : 'none';

        state.method = method;
    });

    // Collapsible button
    document.querySelector('.collapsible-btn').addEventListener('click', function () {
        this.classList.toggle('active');
        const content = document.querySelector('.collapsible-content');
        content.classList.toggle('active');

        const icon = this.querySelector('i');
        icon.classList.toggle('fa-chevron-down');
        icon.classList.toggle('fa-chevron-up');
    });

    // Action buttons
    const optimizeBtn = document.getElementById('optimizeBtn');
    if (optimizeBtn) optimizeBtn.addEventListener('click', runOptimization);

    const backtestBtn = document.getElementById('backtestBtn');
    if (backtestBtn) backtestBtn.addEventListener('click', runBacktest);

    const exportBtn = document.getElementById('exportBtn');
    if (exportBtn) exportBtn.addEventListener('click', exportResults);

    // Add View Button
    const addViewBtn = document.getElementById('addViewBtn');
    if (addViewBtn) {
        addViewBtn.addEventListener('click', addView);
    }

    // Max Weight Slider Update
    const maxWeight = document.getElementById('maxWeight');
    const maxWeightVal = document.getElementById('maxWeightVal');

    function updateSlider(e) {
        const val = e.target.value;
        // Update Text
        if (maxWeightVal) {
            maxWeightVal.textContent = Math.round(val * 100) + '%';
        }
        // Update Visual Gradient
        const min = parseFloat(e.target.min) || 0;
        const max = parseFloat(e.target.max) || 1;
        const percent = (val - min) / (max - min) * 100;
        e.target.style.background = `linear-gradient(to right, #6366F1 0%, #6366F1 ${percent}%, #E2E8F0 ${percent}%, #E2E8F0 100%)`;
    }

    if (maxWeight) {
        // Initialize visual on load
        const min = parseFloat(maxWeight.min) || 0;
        const max = parseFloat(maxWeight.max) || 1;
        const val = parseFloat(maxWeight.value) || 1;
        const percent = (val - min) / (max - min) * 100;
        maxWeight.style.background = `linear-gradient(to right, #6366F1 0%, #6366F1 ${percent}%, #E2E8F0 ${percent}%, #E2E8F0 100%)`;

        // Add listener
        maxWeight.addEventListener('input', updateSlider);
    }
}

// Set default dates
function setDefaultDates() {
    const endDate = new Date();
    const startDate = new Date();
    startDate.setFullYear(startDate.getFullYear() - 3);

    document.getElementById('endDate').valueAsDate = endDate;
    document.getElementById('startDate').valueAsDate = startDate;
}

// Run optimization
async function runOptimization() {
    try {
        showLoading(true);
        hideWelcome();

        // Get form values
        const stockMethod = document.querySelector('input[name="stockMethod"]:checked').value;
        let tickers;

        if (stockMethod === 'preset') {
            if (!state.selectedPreset) {
                throw new Error('Please select a preset portfolio');
            }
            tickers = state.presets[state.selectedPreset];
        } else if (stockMethod === 'multi') {
            if (state.selectedStocks.size === 0) {
                throw new Error('Please select at least one stock');
            }
            tickers = Array.from(state.selectedStocks);
        } else {
            const customInput = document.getElementById('customTickers').value;
            if (!customInput) {
                throw new Error('Please enter ticker symbols');
            }
            tickers = customInput.split(',').map(t => t.trim().toUpperCase()).filter(t => t);
        }

        const startDate = document.getElementById('startDate').value;
        const endDate = document.getElementById('endDate').value;
        const method = document.getElementById('optimMethod').value;
        const useML = document.getElementById('useML').checked;
        const objective = document.getElementById('mvObjective').value;

        if (!startDate || !endDate) {
            throw new Error('Please select date range');
        }

        state.tickers = tickers;
        state.method = method;

        // Call API
        const response = await fetch(`${API_URL}/api/optimize`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                tickers,
                start_date: startDate,
                end_date: endDate,
                method,
                use_ml: useML,
                objective,
                // Advanced Params
                views: state.views,
                use_hrp: document.getElementById('useHRP').checked,
                risk_aversion: parseFloat(document.getElementById('riskAversion').value) || 2.5,
                max_position_weight: parseFloat(document.getElementById('maxWeight').value) || 1.0
            })
        });

        if (!response.ok) {
            const error = await response.json();
            throw new Error(error.error || 'Optimization failed');
        }

        const data = await response.json();
        state.sessionId = data.session_id;

        // Display results
        displayOptimizationResults(data);

        // Load historical data
        await loadHistoricalData();

        // Enable backtest button
        document.getElementById('backtestBtn').disabled = false;
        document.getElementById('exportBtn').disabled = false;

        showAlert('Optimization completed successfully!', 'success');
    } catch (error) {
        showAlert('Error: ' + error.message, 'error');
        console.error(error);
    } finally {
        showLoading(false);
    }
}

// Display optimization results
function displayOptimizationResults(data) {
    // Show results section
    document.getElementById('optimizationResults').style.display = 'block';
    document.getElementById('backtestResults').style.display = 'none';

    // Update metrics
    const stats = data.statistics;
    document.getElementById('expectedReturn').textContent = (stats.expected_return * 100).toFixed(2) + '%';
    document.getElementById('volatility').textContent = (stats.volatility * 100).toFixed(2) + '%';
    document.getElementById('sharpeRatio').textContent = stats.sharpe_ratio.toFixed(3);

    // Display weights chart
    displayWeightsChart(data.weights);

    // Display weights table
    displayWeightsTable(data.weights);
}

// Display weights as pie chart
function displayWeightsChart(weights) {
    const ctx = document.getElementById('weightsChart');

    // Destroy existing chart
    if (state.charts.weights) {
        state.charts.weights.destroy();
    }

    const labels = Object.keys(weights);
    const values = Object.values(weights);

    state.charts.weights = new Chart(ctx, {
        type: 'pie',
        data: {
            labels: labels,
            datasets: [{
                data: values,
                backgroundColor: [
                    '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728',
                    '#9467bd', '#8c564b', '#e377c2', '#7f7f7f',
                    '#bcbd22', '#17becf'
                ]
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            plugins: {
                legend: {
                    position: 'bottom'
                },
                tooltip: {
                    callbacks: {
                        label: function (context) {
                            return context.label + ': ' + (context.parsed * 100).toFixed(2) + '%';
                        }
                    }
                }
            }
        }
    });
}

// Display weights table
function displayWeightsTable(weights) {
    const container = document.getElementById('weightsTable');
    const initialCapital = parseFloat(document.getElementById('initialCapital').value);

    let html = '<table><thead><tr><th>Ticker</th><th>Weight</th><th>Percentage</th><th>Amount ($)</th></tr></thead><tbody>';

    for (const [ticker, weight] of Object.entries(weights)) {
        html += `<tr>
            <td><strong>${ticker}</strong></td>
            <td>${weight.toFixed(4)}</td>
            <td>${(weight * 100).toFixed(2)}%</td>
            <td>$${(weight * initialCapital).toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}</td>
        </tr>`;
    }

    html += '</tbody></table>';
    container.innerHTML = html;
}

// Load historical data
async function loadHistoricalData() {
    try {
        const response = await fetch(`${API_URL}/api/historical-data`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ session_id: state.sessionId })
        });

        const data = await response.json();

        // Display price chart
        displayPriceChart(data.dates, data.prices);

        // Display correlation matrix
        displayCorrelationMatrix(data.correlation);
    } catch (error) {
        console.error('Error loading historical data:', error);
    }
}

// Display price chart
function displayPriceChart(dates, prices) {
    const ctx = document.getElementById('pricesChart');

    if (state.charts.prices) {
        state.charts.prices.destroy();
    }

    const datasets = [];
    const colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2'];

    let i = 0;
    for (const [ticker, values] of Object.entries(prices)) {
        datasets.push({
            label: ticker,
            data: values,
            borderColor: colors[i % colors.length],
            backgroundColor: 'transparent',
            borderWidth: 2,
            tension: 0.1
        });
        i++;
    }

    state.charts.prices = new Chart(ctx, {
        type: 'line',
        data: {
            labels: dates,
            datasets: datasets
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            plugins: {
                title: {
                    display: true,
                    text: 'Normalized Price (Base = 100)'
                },
                legend: {
                    position: 'bottom'
                }
            },
            scales: {
                y: {
                    title: {
                        display: true,
                        text: 'Normalized Price'
                    }
                }
            }
        }
    });
}

// Display correlation matrix as heatmap
function displayCorrelationMatrix(correlation) {
    const ctx = document.getElementById('correlationChart');

    if (state.charts.correlation) {
        state.charts.correlation.destroy();
    }

    const tickers = Object.keys(correlation);
    const matrix = [];

    tickers.forEach(ticker1 => {
        const row = [];
        tickers.forEach(ticker2 => {
            row.push(correlation[ticker1][ticker2]);
        });
        matrix.push(row);
    });

    // Create a simple bar chart representation (Chart.js doesn't have native heatmap)
    // For production, consider using a dedicated heatmap library
    const canvas = ctx;
    const context = canvas.getContext('2d');

    const cellSize = Math.min(canvas.width / tickers.length, 50);
    canvas.height = cellSize * tickers.length + 50;

    context.clearRect(0, 0, canvas.width, canvas.height);
    context.font = '12px Arial';

    // Draw cells
    matrix.forEach((row, i) => {
        row.forEach((value, j) => {
            const x = j * cellSize + 50;
            const y = i * cellSize + 20;

            // Color based on correlation
            const red = value < 0 ? Math.abs(value) * 255 : 0;
            const green = value > 0 ? value * 255 : 0;
            const blue = 100;

            context.fillStyle = `rgb(${red}, ${green}, ${blue})`;
            context.fillRect(x, y, cellSize - 2, cellSize - 2);

            // Add value text
            context.fillStyle = 'white';
            context.textAlign = 'center';
            context.fillText(value.toFixed(2), x + cellSize / 2, y + cellSize / 2 + 4);
        });

        // Add row label
        context.fillStyle = 'black';
        context.textAlign = 'right';
        context.fillText(tickers[i], 45, i * cellSize + 35);
    });

    // Add column labels
    tickers.forEach((ticker, i) => {
        context.fillStyle = 'black';
        context.textAlign = 'center';
        context.fillText(ticker, i * cellSize + cellSize / 2 + 50, 15);
    });
}

// Run backtest
async function runBacktest() {
    try {
        showLoading(true);

        const rebalanceFreq = document.getElementById('rebalanceFreq').value;

        const response = await fetch(`${API_URL}/api/backtest`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                session_id: state.sessionId,
                method: state.method,
                rebalance_frequency: rebalanceFreq
            })
        });

        if (!response.ok) {
            const error = await response.json();
            throw new Error(error.error || 'Backtest failed');
        }

        const data = await response.json();

        // Display backtest results
        displayBacktestResults(data);

        showAlert('Backtest completed successfully!', 'success');
    } catch (error) {
        showAlert('Error: ' + error.message, 'error');
        console.error(error);
    } finally {
        showLoading(false);
    }
}

// Display backtest results
function displayBacktestResults(data) {
    // Show backtest section
    document.getElementById('backtestResults').style.display = 'block';

    // Update metrics
    const m = data.metrics;
    document.getElementById('totalReturn').textContent = (m.total_return * 100).toFixed(2) + '%';
    document.getElementById('annualReturn').textContent = (m.annual_return * 100).toFixed(2) + '%';
    document.getElementById('backtestSharpe').textContent = m.sharpe_ratio.toFixed(3);
    document.getElementById('maxDrawdown').textContent = (m.max_drawdown * 100).toFixed(2) + '%';
    document.getElementById('winRate').textContent = (m.win_rate * 100).toFixed(2) + '%';
    document.getElementById('numTrades').textContent = m.n_trades;

    // Display charts
    displayCumulativeReturnsChart(data.timeseries);
    displayDrawdownChart(data.timeseries);

    // Display detailed metrics table
    displayDetailedMetrics(m);

    // Display trades table
    displayTradesTable(data.trades || []);
}

// Display cumulative returns chart
function displayCumulativeReturnsChart(timeseries) {
    const ctx = document.getElementById('cumulativeReturnsChart');

    if (state.charts.cumulative) {
        state.charts.cumulative.destroy();
    }

    state.charts.cumulative = new Chart(ctx, {
        type: 'line',
        data: {
            labels: timeseries.dates,
            datasets: [{
                label: 'Cumulative Returns',
                data: timeseries.cumulative_returns,
                borderColor: '#1f77b4',
                backgroundColor: 'rgba(31, 119, 180, 0.1)',
                fill: true,
                borderWidth: 2,
                tension: 0.1
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            plugins: {
                legend: {
                    display: false
                }
            },
            scales: {
                y: {
                    title: {
                        display: true,
                        text: 'Cumulative Return'
                    }
                }
            }
        }
    });
}

// Display drawdown chart
function displayDrawdownChart(timeseries) {
    const ctx = document.getElementById('drawdownChart');

    if (state.charts.drawdown) {
        state.charts.drawdown.destroy();
    }

    state.charts.drawdown = new Chart(ctx, {
        type: 'line',
        data: {
            labels: timeseries.dates,
            datasets: [{
                label: 'Drawdown',
                data: timeseries.drawdown.map(d => d * 100),
                borderColor: '#d62728',
                backgroundColor: 'rgba(214, 39, 40, 0.1)',
                fill: true,
                borderWidth: 2,
                tension: 0.1
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            plugins: {
                legend: {
                    display: false
                }
            },
            scales: {
                y: {
                    title: {
                        display: true,
                        text: 'Drawdown (%)'
                    }
                }
            }
        }
    });
}

// Display detailed metrics table
function displayDetailedMetrics(metrics) {
    const container = document.getElementById('detailedMetrics');

    const rows = [
        ['Total Return', (metrics.total_return * 100).toFixed(2) + '%'],
        ['Annual Return', (metrics.annual_return * 100).toFixed(2) + '%'],
        ['Annual Volatility', (metrics.annual_volatility * 100).toFixed(2) + '%'],
        ['Sharpe Ratio', metrics.sharpe_ratio.toFixed(3)],
        ['Sortino Ratio', metrics.sortino_ratio.toFixed(3)],
        ['Calmar Ratio', metrics.calmar_ratio.toFixed(3)],
        ['Max Drawdown', (metrics.max_drawdown * 100).toFixed(2) + '%'],
        ['Win Rate', (metrics.win_rate * 100).toFixed(2) + '%'],
        ['Profit Factor', metrics.profit_factor.toFixed(3)],
        ['VaR (95%)', (metrics.var_95 * 100).toFixed(4) + '%'],
        ['CVaR (95%)', (metrics.cvar_95 * 100).toFixed(4) + '%'],
        ['Number of Trades', metrics.n_trades],
        ['Total Costs', '$' + metrics.total_costs.toLocaleString('en-US', { minimumFractionDigits: 2 })]
    ];

    let html = '<table><thead><tr><th>Metric</th><th>Value</th></tr></thead><tbody>';
    rows.forEach(row => {
        html += `<tr><td>${row[0]}</td><td><strong>${row[1]}</strong></td></tr>`;
    });
    html += '</tbody></table>';

    container.innerHTML = html;
}

// Display trades table
function displayTradesTable(trades) {
    const container = document.getElementById('tradesTable');

    if (!trades || trades.length === 0) {
        container.innerHTML = '<p style="text-align: center; color: var(--text-muted); padding: 20px;">No trades recorded</p>';
        return;
    }

    let html = '<table><thead><tr><th>#</th><th>Date</th><th>Portfolio Value</th><th>Transaction Cost</th><th>Changes</th></tr></thead><tbody>';

    trades.forEach(trade => {
        html += `<tr>
            <td><strong>${trade.trade_number}</strong></td>
            <td>${trade.date}</td>
            <td>$${trade.portfolio_value.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}</td>
            <td>$${trade.transaction_cost.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}</td>
            <td><span style="font-size: 0.9rem;">${trade.changes || 'No significant changes'}</span></td>
        </tr>`;
    });

    html += '</tbody></table>';
    container.innerHTML = html;
}

// Export results
async function exportResults() {
    try {
        const initialCapital = parseFloat(document.getElementById('initialCapital').value);

        const response = await fetch(`${API_URL}/api/export`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                session_id: state.sessionId,
                method: state.method,
                initial_capital: initialCapital
            })
        });

        const data = await response.json();

        // Create and download file
        const blob = new Blob([data.csv], { type: 'text/csv' });
        const url = window.URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = data.filename;
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        window.URL.revokeObjectURL(url);

        showAlert('Results exported successfully!', 'success');
    } catch (error) {
        showAlert('Error exporting results: ' + error.message, 'error');
    }
}

// Utility functions
function showLoading(show) {
    document.getElementById('loadingIndicator').style.display = show ? 'block' : 'none';
}

function hideWelcome() {
    document.getElementById('welcomeMessage').style.display = 'none';
}

function showAlert(message, type = 'info') {
    // Create toast container if it doesn't exist
    let toastContainer = document.getElementById('toast-container');
    if (!toastContainer) {
        toastContainer = document.createElement('div');
        toastContainer.id = 'toast-container';
        toastContainer.className = 'toast-container';
        document.body.appendChild(toastContainer);
    }

    // Create toast element
    const toast = document.createElement('div');
    toast.className = `toast toast-${type}`;

    // Icon mapping
    const icons = {
        'success': 'fa-check-circle',
        'error': 'fa-exclamation-circle',
        'warning': 'fa-exclamation-triangle',
        'info': 'fa-info-circle'
    };

    toast.innerHTML = `
        <div class="toast-icon">
            <i class="fas ${icons[type] || icons.info}"></i>
        </div>
        <div class="toast-content">
            <div class="toast-message">${message}</div>
        </div>
        <button class="toast-close" onclick="this.parentElement.remove()">
            <i class="fas fa-times"></i>
        </button>
    `;

    // Add to container
    toastContainer.appendChild(toast);

    // Trigger animation
    setTimeout(() => toast.classList.add('toast-show'), 10);

    // Auto remove after 5 seconds
    setTimeout(() => {
        toast.classList.remove('toast-show');
        setTimeout(() => toast.remove(), 300);
    }, 5000);
}
// Add Black-Litterman View
function addView() {
    const ticker = document.getElementById('viewTicker').value.toUpperCase();
    const ret = parseFloat(document.getElementById('viewReturn').value);
    const conf = parseFloat(document.getElementById('viewConf').value);

    if (!ticker || isNaN(ret) || isNaN(conf)) {
        showAlert('Please fill all view fields', 'error');
        return;
    }

    // Create view object
    const view = {
        type: 'absolute',
        asset: ticker,
        return: ret / 100, // Convert percentage to decimal
        confidence: conf
    };

    state.views.push(view);
    renderViews();

    // Clear inputs
    document.getElementById('viewTicker').value = '';
    document.getElementById('viewReturn').value = '';
    document.getElementById('viewConf').value = '0.5';
}

// Render Views List
function renderViews() {
    const list = document.getElementById('viewsList');
    list.innerHTML = '';

    state.views.forEach((view, index) => {
        const li = document.createElement('li');
        li.innerHTML = `
            ${view.asset}: ${(view.return * 100).toFixed(1)}% (Conf: ${view.confidence}) 
            <button onclick="removeView(${index})" style="color:red;border:none;background:none;cursor:pointer;">&times;</button>
        `;
        list.appendChild(li);
    });
}

// Remove View
function removeView(index) {
    state.views.splice(index, 1);
    renderViews();
}
window.removeView = removeView;
