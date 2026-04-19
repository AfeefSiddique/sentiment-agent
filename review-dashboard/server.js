const express = require("express");
const axios = require("axios");
const cors = require("cors");
const fs = require("fs");
const path = require("path");
const session = require("express-session");

const app = express();
const PORT = 4000;

// ── Config ─────────────────────────────────────────────────
const SENTIMENT_API = "http://localhost:8000/api/v1/analyze";
const API_KEY = "244466666";
const REVIEWS_FILE = path.join(__dirname, "data", "reviews.json");
const ADMIN_FILE = path.join(__dirname, "data", "admin.json");

// ── Init admin credentials if not exists ──────────────────
if (!fs.existsSync(ADMIN_FILE)) {
  fs.writeFileSync(
    ADMIN_FILE,
    JSON.stringify({ username: "Admin", password: "password" }, null, 2)
  );
}

// ── Middleware ─────────────────────────────────────────────
app.use(cors());
app.use(express.json());
app.use(express.urlencoded({ extended: true }));
app.use(
  session({
    secret: "4utech-secret-key",
    resave: false,
    saveUninitialized: false,
    cookie: { maxAge: 1000 * 60 * 60 * 2 },
  })
);
app.use(express.static(path.join(__dirname, "public")));

// ── Auth Middleware ────────────────────────────────────────
function requireAuth(req, res, next) {
  if (req.session && req.session.admin) return next();
  res.status(401).json({ error: "Unauthorized" });
}

// ── Helpers ────────────────────────────────────────────────
function loadReviews() {
  const data = fs.readFileSync(REVIEWS_FILE, "utf-8");
  return JSON.parse(data);
}

function saveReviews(reviews) {
  fs.writeFileSync(REVIEWS_FILE, JSON.stringify(reviews, null, 2));
}

// ── Admin Auth Routes ──────────────────────────────────────
app.post("/auth/login", (req, res) => {
  const { username, password } = req.body;
  const admin = JSON.parse(fs.readFileSync(ADMIN_FILE, "utf-8"));
  if (username === admin.username && password === admin.password) {
    req.session.admin = true;
    res.json({ success: true });
  } else {
    res.status(401).json({ error: "Invalid username or password" });
  }
});

app.post("/auth/logout", (req, res) => {
  req.session.destroy();
  res.json({ success: true });
});

app.get("/auth/check", (req, res) => {
  res.json({ loggedIn: !!req.session.admin });
});

// ── Client Route ───────────────────────────────────────────
app.post("/feedback", async (req, res) => {
  const { name, email, text, context } = req.body;

  if (!name || !email || !text)
    return res.status(400).json({ error: "Name, email and feedback are required" });

  const emailRegex = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;
  if (!emailRegex.test(email))
    return res.status(400).json({ error: "Invalid email address" });

  try {
    const sentimentResponse = await axios.post(
      SENTIMENT_API,
      { text: text.trim(), context: context || "product_review", include_metadata: false },
      { headers: { "Content-Type": "application/json", "X-API-Key": API_KEY } }
    );

    const result = sentimentResponse.data.result;
    const review = {
      id: Date.now(),
      name: name.trim(),
      email: email.trim().toLowerCase(),
      text: text.trim(),
      context: context || "product_review",
      label: result.label,
      score: result.score,
      confidence: result.confidence,
      tone: result.tone,
      date: new Date().toISOString(),
    };

    const reviews = loadReviews();
    reviews.unshift(review);
    saveReviews(reviews);
    res.json({ success: true });
  } catch (error) {
    console.error("Sentiment API error:", error.message);
    res.status(500).json({ error: "Failed to analyze feedback. Please try again." });
  }
});

// ── Admin Routes (protected) ───────────────────────────────
app.get("/admin/reviews", requireAuth, (req, res) => {
  const reviews = loadReviews();
  const { filter } = req.query;
  if (filter && filter !== "all") return res.json(reviews.filter((r) => r.label === filter));
  res.json(reviews);
});

app.delete("/admin/reviews/:id", requireAuth, (req, res) => {
  const id = parseInt(req.params.id);
  saveReviews(loadReviews().filter((r) => r.id !== id));
  res.json({ success: true });
});

app.get("/admin/stats", requireAuth, (req, res) => {
  const reviews = loadReviews();
  const total = reviews.length;
  const counts = { "Very Positive": 0, Positive: 0, Neutral: 0, Negative: 0, "Very Negative": 0 };
  reviews.forEach((r) => { if (counts[r.label] !== undefined) counts[r.label]++; });
  const avgScore = total > 0 ? (reviews.reduce((sum, r) => sum + r.score, 0) / total).toFixed(2) : 0;
  res.json({ total, counts, avgScore });
});

// ── Corrections Routes ─────────────────────────────────────

const CORRECTIONS_FILE = path.join(__dirname, "data", "corrections.json");

if (!fs.existsSync(CORRECTIONS_FILE)) {
  fs.writeFileSync(CORRECTIONS_FILE, JSON.stringify([], null, 2));
}

function loadCorrections() {
  const data = fs.readFileSync(CORRECTIONS_FILE, "utf-8");
  return JSON.parse(data);
}

function saveCorrections(corrections) {
  fs.writeFileSync(CORRECTIONS_FILE, JSON.stringify(corrections, null, 2));
}

app.post("/admin/corrections", requireAuth, (req, res) => {
  const { reviewId, originalLabel, correctedLabel, reviewText, reviewerName } = req.body;
  if (!reviewId || !correctedLabel)
    return res.status(400).json({ error: "reviewId and correctedLabel are required" });

  const correction = {
    id: Date.now(), reviewId, reviewerName, reviewText,
    originalLabel, correctedLabel, date: new Date().toISOString(),
  };

  const corrections = loadCorrections();
  const exists = corrections.find((c) => c.reviewId === reviewId);
  if (exists) {
    exists.correctedLabel = correctedLabel;
    exists.date = correction.date;
    saveCorrections(corrections);
    return res.json({ success: true, updated: true });
  }

  corrections.unshift(correction);
  saveCorrections(corrections);
  res.json({ success: true });
});

app.get("/admin/corrections", requireAuth, (req, res) => {
  res.json(loadCorrections());
});

app.delete("/admin/corrections/:id", requireAuth, (req, res) => {
  const id = parseInt(req.params.id);
  saveCorrections(loadCorrections().filter((c) => c.id !== id));
  res.json({ success: true });
});

app.get("/admin/corrections/stats", requireAuth, (req, res) => {
  const corrections = loadCorrections();
  const breakdown = {};
  corrections.forEach((c) => {
    const key = `${c.originalLabel} → ${c.correctedLabel}`;
    breakdown[key] = (breakdown[key] || 0) + 1;
  });
  res.json({ total: corrections.length, breakdown });
});


// ── Start ──────────────────────────────────────────────────
app.listen(PORT, () => {
  console.log(`4utech Feedback System running at http://localhost:${PORT}`);
  console.log(`Admin dashboard: http://localhost:${PORT}/admin.html`);
  console.log(`Make sure FastAPI is running at http://localhost:8000`);
});

