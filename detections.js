export default async function handler(req, res) {
  const supabaseUrl = process.env.SUPABASE_URL;
  const supabaseKey = process.env.SUPABASE_ANON_KEY;

  if (!supabaseUrl || !supabaseKey) {
    return res.status(500).json({ error: "Missing Supabase environment variables." });
  }

  const headers = {
    apikey: supabaseKey,
    Authorization: `Bearer ${supabaseKey}`,
    "Content-Type": "application/json"
  };

  if (req.method === "GET") {
    const response = await fetch(
      `${supabaseUrl}/rest/v1/detections?select=*&order=created_at.desc&limit=50`,
      { headers }
    );
    const data = await response.json();
    return res.status(response.status).json(data);
  }

  if (req.method === "POST") {
    const { model, label, confidence, source } = req.body || {};
    const response = await fetch(`${supabaseUrl}/rest/v1/detections`, {
      method: "POST",
      headers: {
        ...headers,
        Prefer: "return=representation"
      },
      body: JSON.stringify({ model, label, confidence, source })
    });
    const data = await response.json();
    return res.status(response.status).json(data);
  }

  return res.status(405).json({ error: "Method not allowed" });
}
