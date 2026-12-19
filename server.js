const express = require("express");
const path = require("path");
const dotenv = require("dotenv");
const { createClient } = require("@supabase/supabase-js");

dotenv.config();

const app = express();
const PORT = process.env.PORT || 3000;

app.use(express.json());
app.use(express.static(path.join(__dirname, "public")));

const supabaseUrl = process.env.SUPABASE_URL;
const supabaseKey = process.env.SUPABASE_ANON_KEY;
const isValidUrl =
  supabaseUrl &&
  (supabaseUrl.startsWith("https://") || supabaseUrl.startsWith("http://"));
const supabase =
  isValidUrl && supabaseKey ? createClient(supabaseUrl, supabaseKey) : null;

app.get("/api/detections", async (req, res) => {
  if (!supabase) {
    return res.status(500).json({ error: "Supabase is not configured in .env" });
  }
  const { data, error } = await supabase
    .from("detections")
    .select("*")
    .order("created_at", { ascending: false })
    .limit(50);

  if (error) {
    return res.status(500).json({ error: error.message });
  }
  res.json(data);
});

app.post("/api/detections", async (req, res) => {
  if (!supabase) {
    return res.status(500).json({ error: "Supabase is not configured in .env" });
  }
  const { model_used, detected_label, confidence, source_type } = req.body;
  const { data, error } = await supabase
    .from("detections")
    .insert([{ model_used, detected_label, confidence, source_type }])
    .select()
    .single();

  if (error) {
    return res.status(500).json({ error: error.message });
  }
  res.status(201).json(data);
});

if (require.main === module) {
  app.listen(PORT, () => {
    console.log(`Server running at http://localhost:${PORT}`);
  });
}

module.exports = app;