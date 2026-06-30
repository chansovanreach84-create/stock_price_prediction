const predictionRows = document.querySelector("#predictionRows");
const predictButton = document.querySelector("#predictButton");
const formPredictButton = document.querySelector("#formPredictButton");
const downloadButton = document.querySelector("#downloadButton");
const refreshButton = document.querySelector("#refreshButton");
const stockSymbol = document.querySelector("#stockSymbol");
const forecastDays = document.querySelector("#forecastDays");
const sequenceWindow = document.querySelector("#sequenceWindow");
const windowValue = document.querySelector("#windowValue");
const predictedPrice = document.querySelector("#predictedPrice");
const priceChange = document.querySelector("#priceChange");
const resultSummary = document.querySelector("#resultSummary");
const datasetFile = document.querySelector("#datasetFile");
const datasetMessage = document.querySelector("#datasetMessage");
const resultNote = document.querySelector("#resultNote");
const chartTitle = document.querySelector("#chartTitle");
const actualPath = document.querySelector("#actualPath");
const predictedPath = document.querySelector("#predictedPath");
const areaPath = document.querySelector("#areaPath");
const maeValue = document.querySelector("#maeValue");
const rmseValue = document.querySelector("#rmseValue");
const r2Value = document.querySelector("#r2Value");
const accuracyValue = document.querySelector("#accuracyValue");

let uploadedDataset = null;
let latestPredictionRows = [];

const baseRows = [
  { date: "2026-06-21", actual: 178.24, predicted: 179.18, signal: "Buy" },
  { date: "2026-06-22", actual: 180.63, predicted: 181.04, signal: "Buy" },
  { date: "2026-06-23", actual: 181.18, predicted: 180.92, signal: "Hold" },
  { date: "2026-06-24", actual: 182.75, predicted: 183.21, signal: "Buy" },
  { date: "2026-06-25", actual: 183.12, predicted: 184.62, signal: "Buy" },
];

function currency(value) {
  return new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: "USD",
  }).format(value);
}

function renderRows(rows) {
  latestPredictionRows = rows;

  predictionRows.innerHTML = rows
    .map(
      (row) => `
        <tr>
          <td>${row.date}</td>
          <td>${currency(row.actual)}</td>
          <td>${currency(row.predicted)}</td>
          <td><span class="signal ${row.signal.toLowerCase()}">${row.signal}</span></td>
        </tr>
      `
    )
    .join("");
}

function setMessage(text, type = "") {
  datasetMessage.textContent = text;
  datasetMessage.className = `dataset-message ${type}`.trim();
}

function splitCsvLine(line) {
  const cells = [];
  let value = "";
  let insideQuotes = false;

  for (const character of line) {
    if (character === '"') {
      insideQuotes = !insideQuotes;
    } else if (character === "," && !insideQuotes) {
      cells.push(value.trim());
      value = "";
    } else {
      value += character;
    }
  }

  cells.push(value.trim());
  return cells;
}

function parseCsv(text) {
  const lines = text.split(/\r?\n/).filter((line) => line.trim());

  if (lines.length < 2) {
    throw new Error("The CSV needs a header row and at least one data row.");
  }

  const headers = splitCsvLine(lines[0]).map((header) =>
    header.replaceAll('"', "").trim()
  );

  return lines.slice(1).map((line) => {
    const cells = splitCsvLine(line);

    return headers.reduce((row, header, index) => {
      row[header] = cells[index]?.replaceAll('"', "").trim() ?? "";
      return row;
    }, {});
  });
}

function findColumn(row, names) {
  const columns = Object.keys(row);

  return columns.find((column) =>
    names.some((name) => column.toLowerCase().includes(name))
  );
}

function cleanNumber(value) {
  return Number(String(value).replace(/[$,%]/g, "").replaceAll(",", ""));
}

function inferSymbolFromFileName(fileName) {
  return fileName
    .replace(/\.[^.]+$/, "")
    .replace(/[_-]+dataset$/i, "")
    .replace(/[_-]+stock$/i, "")
    .replace(/[^a-z0-9]+/gi, " ")
    .trim()
    .toUpperCase();
}

function formatDatasetLabel(dataset) {
  if (!dataset) return "Demo data";
  return `${dataset.symbol || "STOCK"} · ${dataset.fileName}`;
}

function normalizeDataset(rows) {
  const sample = rows.find((row) => Object.keys(row).length > 0);

  if (!sample) {
    throw new Error("No readable rows were found in the CSV.");
  }

  const dateColumn = findColumn(sample, ["date", "time"]) ?? Object.keys(sample)[0];
  const closeColumn =
    findColumn(sample, ["close", "adj close", "price"]) ?? Object.keys(sample)[1];

  if (!closeColumn) {
    throw new Error("Could not find a close price column.");
  }

  const normalized = rows
    .map((row, index) => ({
      date: row[dateColumn] || `Row ${index + 1}`,
      close: cleanNumber(row[closeColumn]),
    }))
    .filter((row) => Number.isFinite(row.close));

  if (normalized.length < 3) {
    throw new Error("The CSV needs at least 3 valid close price values.");
  }

  return { rows: normalized, dateColumn, closeColumn };
}

function createForecast(prices, days) {
  const lookback = prices.slice(-Math.min(10, prices.length));
  const changes = lookback.slice(1).map((price, index) => price - lookback[index]);
  const averageChange =
    changes.reduce((total, change) => total + change, 0) / Math.max(changes.length, 1);
  const lastPrice = prices[prices.length - 1];

  return Array.from({ length: days }, (_, index) => {
    const smoothing = 0.92 + index * 0.015;
    return Number((lastPrice + averageChange * (index + 1) * smoothing).toFixed(2));
  });
}

function calculateMetrics(actual, predicted) {
  const size = Math.min(actual.length, predicted.length);
  const pairs = actual.slice(-size).map((value, index) => ({
    actual: value,
    predicted: predicted[index],
  }));
  const errors = pairs.map((pair) => Math.abs(pair.actual - pair.predicted));
  const squaredErrors = pairs.map((pair) => (pair.actual - pair.predicted) ** 2);
  const mae = errors.reduce((total, error) => total + error, 0) / size;
  const rmse = Math.sqrt(
    squaredErrors.reduce((total, error) => total + error, 0) / size
  );
  const mean = actual.reduce((total, value) => total + value, 0) / actual.length;
  const ssTotal = actual.reduce((total, value) => total + (value - mean) ** 2, 0);
  const ssResidual = squaredErrors.reduce((total, error) => total + error, 0);
  const r2 = Math.max(0, 1 - ssResidual / Math.max(ssTotal, 1));
  const accuracy = Math.max(0, Math.min(99, 100 - (mae / mean) * 100));

  return { mae, rmse, r2, accuracy };
}

function makeLinePath(values) {
  const width = 580;
  const height = 190;
  const left = 20;
  const top = 35;
  const min = Math.min(...values);
  const max = Math.max(...values);
  const range = Math.max(max - min, 1);

  return values
    .map((value, index) => {
      const x = left + (index / Math.max(values.length - 1, 1)) * width;
      const y = top + height - ((value - min) / range) * height;
      return `${index === 0 ? "M" : "L"}${x.toFixed(1)} ${y.toFixed(1)}`;
    })
    .join(" ");
}

function updateChart(actualValues, predictedValues) {
  const actualLine = makeLinePath(actualValues);
  const predictedLine = makeLinePath(predictedValues);

  actualPath.setAttribute("d", actualLine);
  predictedPath.setAttribute("d", predictedLine);
  areaPath.setAttribute("d", `${actualLine} L600 245 L20 245 Z`);
}

function buildPredictionFromDataset() {
  const days = Number(forecastDays.value || 7);
  const symbol = uploadedDataset.symbol || stockSymbol.value.trim().toUpperCase() || "STOCK";
  const source = uploadedDataset.rows;
  const prices = source.map((row) => row.close);
  const forecast = createForecast(prices, days);
  const recentActual = source.slice(-Math.min(days, source.length));
  const trainingPrices = prices.slice(0, -recentActual.length);
  const comparisonBase =
    trainingPrices.length >= 3
      ? trainingPrices
      : prices.slice(0, Math.max(3, prices.length - 1));
  const comparisonPredicted = createForecast(comparisonBase, recentActual.length);
  const metrics = calculateMetrics(
    recentActual.map((row) => row.close),
    comparisonPredicted
  );
  const lastPrice = prices[prices.length - 1];
  const nextPrice = forecast[0];
  const change = ((nextPrice - lastPrice) / lastPrice) * 100;

  const rows = forecast.map((value, index) => ({
    date: `Future Day ${index + 1}`,
    actual: index === 0 ? lastPrice : forecast[index - 1],
    predicted: value,
    signal: value >= (index === 0 ? lastPrice : forecast[index - 1]) ? "Buy" : "Hold",
  }));

  predictedPrice.textContent = currency(nextPrice);
  priceChange.textContent = `${change >= 0 ? "+" : ""}${change.toFixed(2)}%`;
  chartTitle.textContent = `${formatDatasetLabel(uploadedDataset)} · ${source.length} rows`;
  resultSummary.textContent = `${symbol} prediction result: next close ${currency(
    nextPrice
  )} for ${uploadedDataset.fileName}. Showing ${days} forecast day${
    days === 1 ? "" : "s"
  }.`;
  resultNote.textContent = `Forecast result from ${uploadedDataset.fileName}. These rows are generated from the latest close-price trend in your CSV.`;
  maeValue.textContent = metrics.mae.toFixed(2);
  rmseValue.textContent = metrics.rmse.toFixed(2);
  r2Value.textContent = metrics.r2.toFixed(2);
  accuracyValue.textContent = `${metrics.accuracy.toFixed(0)}%`;

  updateChart(source.slice(-20).map((row) => row.close), prices.slice(-19).concat(nextPrice));
  renderRows(rows);

  setMessage(
    `Loaded ${uploadedDataset.fileName}: ${source.length} rows. Plot name is ${symbol}. Using "${uploadedDataset.closeColumn}" as the target price.`,
    "success"
  );
}

function runDemoPrediction() {
  const symbol = stockSymbol.value.trim().toUpperCase() || "AAPL";
  const days = Number(forecastDays.value || 7);
  const windowSize = Number(sequenceWindow.value || 60);
  const movement = (Math.random() * 7 + days * 0.12 + windowSize * 0.01).toFixed(2);
  const nextPrice = 176 + Number(movement);
  const change = ((Number(movement) / 176) * 100).toFixed(2);

  stockSymbol.value = symbol;
  predictedPrice.textContent = currency(nextPrice);
  priceChange.textContent = `+${change}%`;
  chartTitle.textContent = `${symbol} · Demo data`;
  resultSummary.textContent = `${symbol} demo prediction result: next close ${currency(
    nextPrice
  )}. Upload a CSV to use your own data.`;
  resultNote.textContent =
    "Demo prediction rows are shown. Upload a CSV and run prediction to replace them.";

  const updatedRows = baseRows.map((row, index) => {
    const lift = Number((Number(movement) * (index + 1) * 0.08).toFixed(2));

    return {
      ...row,
      predicted: row.predicted + lift,
      signal: lift > 1.1 ? "Buy" : "Hold",
    };
  });

  renderRows(updatedRows);
  setMessage("No CSV loaded yet. Showing demo prediction data.", "");
}

function runPrediction() {
  stockSymbol.value = stockSymbol.value.trim().toUpperCase() || "AAPL";

  if (uploadedDataset) {
    buildPredictionFromDataset();
    return;
  }

  runDemoPrediction();
}

function downloadResult() {
  const rows = latestPredictionRows.length ? latestPredictionRows : baseRows;
  const csv = [
    "Date,Actual,Predicted,Signal",
    ...rows.map((row) =>
      [row.date, row.actual.toFixed(2), row.predicted.toFixed(2), row.signal].join(",")
    ),
  ].join("\n");
  const blob = new Blob([csv], { type: "text/csv" });
  const link = document.createElement("a");
  const symbol = stockSymbol.value.trim().toLowerCase() || "stock";

  link.href = URL.createObjectURL(blob);
  link.download = `${symbol}_prediction_result.csv`;
  link.click();
  URL.revokeObjectURL(link.href);
}

sequenceWindow.addEventListener("input", () => {
  windowValue.textContent = sequenceWindow.value;
});

datasetFile.addEventListener("change", async (event) => {
  const file = event.target.files?.[0];
  if (!file) return;

  try {
    const text = await file.text();
    uploadedDataset = normalizeDataset(parseCsv(text));
    uploadedDataset.fileName = file.name;
    uploadedDataset.symbol = inferSymbolFromFileName(file.name);

    stockSymbol.value = uploadedDataset.symbol || "STOCK";
    chartTitle.textContent = `${formatDatasetLabel(uploadedDataset)} · ready`;
    resultSummary.textContent = `${
      uploadedDataset.symbol || "STOCK"
    } dataset loaded. Click Run Prediction to calculate the forecast.`;
    resultNote.textContent = "Dataset loaded. Run prediction to fill this table with forecast rows.";

    setMessage(
      `Loaded ${file.name}. Symbol changed to ${stockSymbol.value}. Press Run Prediction to see the result.`,
      "success"
    );
  } catch (error) {
    uploadedDataset = null;
    setMessage(error.message, "error");
  }
});

document
.getElementById("predictButton")
.addEventListener("click",runPrediction);

document
.getElementById("formPredictButton")
.addEventListener("click",runPrediction);

formPredictButton.addEventListener("click", runPrediction);
refreshButton.addEventListener("click", runPrediction);
downloadButton.addEventListener("click", downloadResult);

renderRows(baseRows);
async function runPrediction() {

    const ticker = document
        .getElementById("stockSymbol")
        .value
        .trim();

    try {

        const response = await fetch(
            `http://127.0.0.1:8000/predict?ticker=${ticker}`
        );

        if (!response.ok) {
            throw new Error("Prediction failed");
        }

        const data = await response.json();

        updateDashboard(data);

    } catch (err) {

        alert(err.message);

    }

}
function updateDashboard(data){

    document.getElementById("predictedPrice").textContent =
        "$" + data.predicted_price;

    document.getElementById("priceChange").textContent =
        data.change_percent + "%";

    document.getElementById("maeValue").textContent =
        "--";

    document.getElementById("rmseValue").textContent =
        "--";

    document.getElementById("accuracyValue").textContent =
        "--";

    document.getElementById("chartTitle").textContent =
        data.ticker + " · Last 60 Days";

}
const tbody = document.getElementById("predictionRows");

tbody.innerHTML = "";

data.history.forEach(item=>{

    tbody.innerHTML += `
        <tr>
            <td>${item.date}</td>
            <td>${item.close}</td>
            <td>-</td>
            <td>Hold</td>
        </tr>
    `;

});