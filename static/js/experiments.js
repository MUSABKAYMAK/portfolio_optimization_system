// Experiments Page JavaScript

const API_URL = window.location.origin;

// State
let state = {
    presets: {},
    currentResults: null,
    charts: {}
};

// Initialize
document.addEventListener('DOMContentLoaded', () => {
    initializeApp();
    setupEventListeners();
    setDefaultDates();
});

async function initializeApp() {
    try {
        // Load presets
        const response = await fetch(`${API_URL}/api/presets`);
        state.presets = await response.json();

        // Populate preset dropdown
        const presetSelect = document.getElementById('experimentPortfolio');
        // Keep the custom option, just add presets
        for (const [name, tickers] of Object.entries(state.presets)) {
            const option = document.createElement('option');
            option.value = name;
            option.textContent = `${name} (${tickers.join(', ')})`;
            option.dataset.tickers = JSON.stringify(tickers);
            presetSelect.appendChild(option);
        }
    } catch (error) {
        showAlert('Error loading presets: ' + error.message, 'error');
    }
}

function setupEventListeners() {
    // Portfolio selection
    document.getElementById('experimentPortfolio').addEventListener('change', (e) => {
        const customGroup = document.getElementById('customTickersGroup');
        if (e.target.value === 'custom') {
            customGroup.style.display = 'block';
        } else {
            customGroup.style.display = 'none';
        }
    });

    // Run experiment button
    document.getElementById('runExperimentBtn').addEventListener('click', runExperiment);

    // Compare models button
    document.getElementById('compareModelsBtn').addEventListener('click', compareModels);

    // Clear results button
    document.getElementById('clearResultsBtn').addEventListener('click', clearResults);
}

function setDefaultDates() {
    const today = new Date();
    const threeYearsAgo = new Date();
    threeYearsAgo.setFullYear(today.getFullYear() - 3);
    const oneYearAgo = new Date();
    oneYearAgo.setFullYear(today.getFullYear() - 1);

    // Set test start date to one day after training end
    const testStart = new Date(oneYearAgo);
    testStart.setDate(testStart.getDate() + 1);

    document.getElementById('trainStartDate').valueAsDate = threeYearsAgo;
    document.getElementById('trainEndDate').valueAsDate = oneYearAgo;
    document.getElementById('testStartDate').valueAsDate = testStart;
    document.getElementById('testEndDate').valueAsDate = today;
}

async function runExperiment() {
    try {
        // Get tickers
        const presetSelect = document.getElementById('experimentPortfolio');
        let tickers;

        if (presetSelect.value === 'custom') {
            const customInput = document.getElementById('customTickersInput').value;
            if (!customInput) {
                throw new Error('Please enter custom tickers or select a preset');
            }
            tickers = customInput.split(',').map(t => t.trim().toUpperCase()).filter(t => t);
        } else if (presetSelect.value) {
            tickers = state.presets[presetSelect.value];
        } else {
            throw new Error('Please select a portfolio or enter custom tickers');
        }

        if (tickers.length === 0) {
            throw new Error('No valid tickers provided');
        }

        // Get dates
        const trainStart = document.getElementById('trainStartDate').value;
        const trainEnd = document.getElementById('trainEndDate').value;
        const testStart = document.getElementById('testStartDate').value;
        const testEnd = document.getElementById('testEndDate').value;

        if (!trainStart || !trainEnd || !testStart || !testEnd) {
            throw new Error('Please select all date ranges');
        }

        if (new Date(testStart) <= new Date(trainEnd)) {
            throw new Error('Test period must start after training period ends');
        }

        // Get model and strategy
        const mlModel = document.getElementById('mlModel').value;
        const optStrategy = document.getElementById('optStrategy').value;

        // Show loading
        showLoading(true);
        document.getElementById('experimentResults').style.display = 'none';

        // Call API
        const response = await fetch(`${API_URL}/api/experiment`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                tickers,
                train_start_date: trainStart,
                train_end_date: trainEnd,
                test_start_date: testStart,
                test_end_date: testEnd,
                ml_model: mlModel,
                opt_strategy: optStrategy
            })
        });

        if (!response.ok) {
            const error = await response.json();
            throw new Error(error.error || 'Experiment failed');
        }

        const data = await response.json();
        state.currentResults = data;

        // Display results
        displayResults(data);

        // Enable compare button
        document.getElementById('compareModelsBtn').disabled = false;

        showAlert('Experiment completed successfully!', 'success');

    } catch (error) {
        showAlert('Error: ' + error.message, 'error');
        console.error(error);
    } finally {
        showLoading(false);
    }
}

async function compareModels() {
    try {
        // Get tickers
        const presetSelect = document.getElementById('experimentPortfolio');
        let tickers;

        if (presetSelect.value === 'custom') {
            const customInput = document.getElementById('customTickersInput').value;
            tickers = customInput.split(',').map(t => t.trim().toUpperCase()).filter(t => t);
        } else if (presetSelect.value) {
            tickers = state.presets[presetSelect.value];
        } else {
            throw new Error('Please select a portfolio first');
        }

        // Get dates
        const trainStart = document.getElementById('trainStartDate').value;
        const trainEnd = document.getElementById('trainEndDate').value;
        const testStart = document.getElementById('testStartDate').value;
        const testEnd = document.getElementById('testEndDate').value;

        showLoading(true);

        const response = await fetch(`${API_URL}/api/experiment/compare`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                tickers,
                train_start_date: trainStart,
                train_end_date: trainEnd,
                test_start_date: testStart,
                test_end_date: testEnd
            })
        });

        if (!response.ok) {
            const error = await response.json();
            throw new Error(error.error || 'Comparison failed');
        }

        const data = await response.json();
        displayComparison(data.results);

        showAlert('Model comparison completed!', 'success');

    } catch (error) {
        showAlert('Error: ' + error.message, 'error');
        console.error(error);
    } finally {
        showLoading(false);
    }
}

function displayResults(data) {
    const resultsDiv = document.getElementById('experimentResults');
    resultsDiv.style.display = 'block';

    // Update experiment info
    const infoDiv = document.getElementById('experimentInfo');
    infoDiv.innerHTML = `
        <div class="info-item">
            <strong>Model:</strong> ${data.model.replace('_', ' ').toUpperCase()}
        </div>
        <div class="info-item">
            <strong>Strategy:</strong> ${data.strategy.replace('_', ' ').toUpperCase()}
        </div>
        <div class="info-item">
            <strong>Training:</strong> ${data.train_period.start} to ${data.train_period.end} (${data.train_period.days} days)
        </div>
        <div class="info-item">
            <strong>Testing:</strong> ${data.test_period.start} to ${data.test_period.end} (${data.test_period.days} days)
        </div>
    `;

    // Display metrics
    displayMetrics(data.portfolio_metrics);

    // Display charts
    displayPredictionChart(data);
    displayAssetTable(data.asset_details);
    displayErrorChart(data.asset_details);

    // Scroll to results
    resultsDiv.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

function displayMetrics(metrics) {
    const metricsDiv = document.getElementById('experimentMetrics');
    metricsDiv.innerHTML = `
        <div class="metric-card">
            <div class="metric-icon"><i class="fas fa-chart-line"></i></div>
            <div class="metric-content">
                <div class="metric-value">${(metrics.predicted_return * 100).toFixed(2)}%</div>
                <div class="metric-label">Predicted Return</div>
            </div>
        </div>
        <div class="metric-card">
            <div class="metric-icon"><i class="fas fa-check-circle"></i></div>
            <div class="metric-content">
                <div class="metric-value">${(metrics.actual_return * 100).toFixed(2)}%</div>
                <div class="metric-label">Actual Return</div>
            </div>
        </div>
        <div class="metric-card">
            <div class="metric-icon"><i class="fas fa-exclamation-triangle"></i></div>
            <div class="metric-content">
                <div class="metric-value">${(metrics.error * 100).toFixed(2)}%</div>
                <div class="metric-label">Error (${metrics.error_pct.toFixed(1)}%)</div>
            </div>
        </div>
        <div class="metric-card">
            <div class="metric-icon"><i class="fas fa-tachometer-alt"></i></div>
            <div class="metric-content">
                <div class="metric-value">${(metrics.mae * 100).toFixed(2)}%</div>
                <div class="metric-label">Mean Absolute Error</div>
            </div>
        </div>
        <div class="metric-card">
            <div class="metric-icon"><i class="fas fa-percentage"></i></div>
            <div class="metric-content">
                <div class="metric-value">${metrics.mape.toFixed(1)}%</div>
                <div class="metric-label">Mean Absolute % Error</div>
            </div>
        </div>
        <div class="metric-card">
            <div class="metric-icon"><i class="fas fa-chart-bar"></i></div>
            <div class="metric-content">
                <div class="metric-value">${metrics.r2.toFixed(3)}</div>
                <div class="metric-label">R² Score</div>
            </div>
        </div>
    `;
}

function displayPredictionChart(data) {
    const ctx = document.getElementById('predictionChart').getContext('2d');

    // Destroy existing chart
    if (state.charts.prediction) {
        state.charts.prediction.destroy();
    }

    const labels = ['Predicted', 'Actual'];
    const values = [
        data.portfolio_metrics.predicted_return * 100,
        data.portfolio_metrics.actual_return * 100
    ];

    state.charts.prediction = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [{
                label: 'Portfolio Return (%)',
                data: values,
                backgroundColor: [
                    'rgba(99, 102, 241, 0.8)',
                    'rgba(16, 185, 129, 0.8)'
                ],
                borderColor: [
                    'rgba(99, 102, 241, 1)',
                    'rgba(16, 185, 129, 1)'
                ],
                borderWidth: 2
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    display: false
                },
                tooltip: {
                    callbacks: {
                        label: function (context) {
                            return context.parsed.y.toFixed(2) + '%';
                        }
                    }
                }
            },
            scales: {
                y: {
                    beginAtZero: true,
                    ticks: {
                        callback: function (value) {
                            return value.toFixed(1) + '%';
                        }
                    }
                }
            }
        }
    });
}

function displayAssetTable(assetDetails) {
    const tableDiv = document.getElementById('assetPredictionsTable');

    let html = '<table><thead><tr><th>Ticker</th><th>Predicted Return</th><th>Actual Return</th><th>Error</th><th>Error %</th></tr></thead><tbody>';

    assetDetails.forEach(asset => {
        const errorClass = asset.error_pct < 20 ? 'good' : asset.error_pct < 50 ? 'moderate' : 'poor';
        html += `
        <tr class="${errorClass}">
            <td><strong>${asset.ticker}</strong></td>
            <td>${(asset.predicted * 100).toFixed(2)}%</td>
            <td>${(asset.actual * 100).toFixed(2)}%</td>
            <td>${(asset.error * 100).toFixed(2)}%</td>
            <td>${asset.error_pct.toFixed(1)}%</td>
        </tr>`;
    });

    html += '</tbody></table>';
    tableDiv.innerHTML = html;
}

function displayErrorChart(assetDetails) {
    const ctx = document.getElementById('errorChart').getContext('2d');

    if (state.charts.error) {
        state.charts.error.destroy();
    }

    const labels = assetDetails.map(a => a.ticker);
    const errors = assetDetails.map(a => a.error * 100);

    state.charts.error = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [{
                label: 'Prediction Error (%)',
                data: errors,
                backgroundColor: errors.map(e =>
                    e < 5 ? 'rgba(16, 185, 129, 0.8)' :
                        e < 10 ? 'rgba(245, 158, 11, 0.8)' :
                            'rgba(239, 68, 68, 0.8)'
                ),
                borderColor: errors.map(e =>
                    e < 5 ? 'rgba(16, 185, 129, 1)' :
                        e < 10 ? 'rgba(245, 158, 11, 1)' :
                            'rgba(239, 68, 68, 1)'
                ),
                borderWidth: 2
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    display: false
                },
                tooltip: {
                    callbacks: {
                        label: function (context) {
                            return context.parsed.y.toFixed(2) + '% error';
                        }
                    }
                }
            },
            scales: {
                y: {
                    beginAtZero: true,
                    ticks: {
                        callback: function (value) {
                            return value.toFixed(1) + '%';
                        }
                    }
                }
            }
        }
    });
}

function displayComparison(results) {
    const comparisonDiv = document.getElementById('modelComparison');
    comparisonDiv.style.display = 'block';

    const tableDiv = document.getElementById('comparisonTable');

    let html = '<table><thead><tr><th>Model</th><th>Predicted Return</th><th>Actual Return</th><th>Error</th><th>Error %</th><th>MAE</th></tr></thead><tbody>';

    const modelNames = {
        'random_forest': 'Random Forest',
        'xgboost': 'XGBoost',
        'lightgbm': 'LightGBM',
        'ensemble': 'Ensemble'
    };

    for (const [model, data] of Object.entries(results)) {
        const errorClass = data.error_pct < 5 ? 'excellent' : data.error_pct < 15 ? 'good' : 'moderate';
        html += `
        <tr class="${errorClass}">
            <td><strong>${modelNames[model] || model}</strong></td>
            <td>${(data.predicted_return * 100).toFixed(2)}%</td>
            <td>${(data.actual_return * 100).toFixed(2)}%</td>
            <td>${(data.error * 100).toFixed(2)}%</td>
            <td>${data.error_pct.toFixed(1)}%</td>
            <td>${(data.mae * 100).toFixed(2)}%</td>
        </tr>`;
    }

    html += '</tbody></table>';
    tableDiv.innerHTML = html;

    comparisonDiv.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

function clearResults() {
    document.getElementById('experimentResults').style.display = 'none';
    document.getElementById('modelComparison').style.display = 'none';
    state.currentResults = null;

    // Destroy charts
    Object.values(state.charts).forEach(chart => {
        if (chart) chart.destroy();
    });
    state.charts = {};
}

function showLoading(show) {
    document.getElementById('experimentLoading').style.display = show ? 'flex' : 'none';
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

