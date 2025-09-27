package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"strings"
	"time"

	"database/sql"

	"github.com/gin-contrib/cors"
	"github.com/gin-gonic/gin"
	"github.com/joho/godotenv"
	_ "modernc.org/sqlite"
)

type Analysis struct {
	ID            int       `json:"id"`
	Text          string    `json:"text"`
	SentimentType string    `json:"sentiment_type"`
	Score         float64   `json:"score"`
	Confidence    float64   `json:"confidence"`
	Source        string    `json:"source"`
	CreatedAt     time.Time `json:"created_at"`
}

type SentimentRequest struct {
	Text   string `json:"text" binding:"required"`
	Source string `json:"source"`
}

type SentimentResponse struct {
	SentimentType string  `json:"sentiment_type"`
	Score         float64 `json:"score"`
	Confidence    float64 `json:"confidence"`
}

type GroqRequest struct {
	Model    string `json:"model"`
	Messages []struct {
		Role    string `json:"role"`
		Content string `json:"content"`
	} `json:"messages"`
	MaxTokens   int     `json:"max_tokens"`
	Temperature float64 `json:"temperature"`
}

type GroqResponse struct {
	Choices []struct {
		Message struct {
			Content string `json:"content"`
		} `json:"message"`
	} `json:"choices"`
}

var db *sql.DB

func main() {
	var err error

	// Load .env file
	err = godotenv.Load()
	if err != nil {
		log.Fatal("Error loading .env file")
	}

	// Initialize database
	db, err = sql.Open("sqlite", "sentiment.db")
	if err != nil {
		log.Fatal("Failed to connect to database:", err)
	}
	defer db.Close()

	// Create table
	createTable := `
	CREATE TABLE IF NOT EXISTS analyses (
		id INTEGER PRIMARY KEY AUTOINCREMENT,
		text TEXT,
		sentiment_type TEXT,
		score REAL,
		confidence REAL,
		source TEXT,
		created_at DATETIME DEFAULT CURRENT_TIMESTAMP
	);`

	_, err = db.Exec(createTable)
	if err != nil {
		log.Fatal("Failed to create table:", err)
	}

	// Initialize Gin
	r := gin.Default()

	// CORS middleware
	r.Use(cors.New(cors.Config{
		AllowOrigins:     []string{"http://localhost:3000"},
		AllowMethods:     []string{"GET", "POST", "PUT", "DELETE", "OPTIONS"},
		AllowHeaders:     []string{"Origin", "Content-Type", "Accept", "Authorization"},
		ExposeHeaders:    []string{"Content-Length"},
		AllowCredentials: true,
		MaxAge:           12 * time.Hour,
	}))

	// Routes
	r.POST("/analyze/text", analyzeText)
	r.GET("/history", getHistory)
	r.GET("/stats", getStats)

	log.Println("Server running on :8080")
	r.Run(":8080")
}

func analyzeText(c *gin.Context) {
	var req SentimentRequest
	if err := c.ShouldBindJSON(&req); err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}

	// Analyze sentiment using Groq API
	sentiment, err := callGroq(req.Text)
	if err != nil {
		// Fallback to local analysis if API fails
		fmt.Printf("Groq API failed, using local analysis: %v\n", err)
		sentiment = analyzeSentimentLocal(req.Text)
	}

	// Save to database
	query := `INSERT INTO analyses (text, sentiment_type, score, confidence, source, created_at) 
			  VALUES (?, ?, ?, ?, ?, ?)`

	result, err := db.Exec(query, req.Text, sentiment.SentimentType, sentiment.Score,
		sentiment.Confidence, req.Source, time.Now())
	if err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{"error": "Failed to save analysis"})
		return
	}

	id, _ := result.LastInsertId()
	analysis := Analysis{
		ID:            int(id),
		Text:          req.Text,
		SentimentType: sentiment.SentimentType,
		Score:         sentiment.Score,
		Confidence:    sentiment.Confidence,
		Source:        req.Source,
		CreatedAt:     time.Now(),
	}

	c.JSON(http.StatusOK, gin.H{
		"analysis": analysis,
		"message":  "Analysis completed successfully",
	})
}

func getHistory(c *gin.Context) {
	query := `SELECT id, text, sentiment_type, score, confidence, source, created_at 
			  FROM analyses ORDER BY created_at DESC LIMIT 100`

	rows, err := db.Query(query)
	if err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{"error": "Failed to fetch history"})
		return
	}
	defer rows.Close()

	var analyses []Analysis
	for rows.Next() {
		var analysis Analysis
		err := rows.Scan(&analysis.ID, &analysis.Text, &analysis.SentimentType,
			&analysis.Score, &analysis.Confidence, &analysis.Source, &analysis.CreatedAt)
		if err != nil {
			continue
		}
		analyses = append(analyses, analysis)
	}

	c.JSON(http.StatusOK, gin.H{"data": analyses})
}

func getStats(c *gin.Context) {
	var totalCount, positiveCount, negativeCount, neutralCount int

	// Get total count
	db.QueryRow("SELECT COUNT(*) FROM analyses").Scan(&totalCount)

	// Get positive count
	db.QueryRow("SELECT COUNT(*) FROM analyses WHERE sentiment_type = ?", "positive").Scan(&positiveCount)

	// Get negative count
	db.QueryRow("SELECT COUNT(*) FROM analyses WHERE sentiment_type = ?", "negative").Scan(&negativeCount)

	// Get neutral count
	db.QueryRow("SELECT COUNT(*) FROM analyses WHERE sentiment_type = ?", "neutral").Scan(&neutralCount)

	c.JSON(http.StatusOK, gin.H{
		"total":    totalCount,
		"positive": positiveCount,
		"negative": negativeCount,
		"neutral":  neutralCount,
	})
}

// Simple local sentiment analysis (replace with OpenAI API call)
func analyzeSentimentLocal(text string) SentimentResponse {
	// Convert to lowercase for case-insensitive matching
	textLower := strings.ToLower(text)

	// Simple keyword-based sentiment (replace with actual ML model)
	positiveWords := []string{"good", "great", "excellent", "amazing", "wonderful", "fantastic", "love", "happy", "best", "awesome", "perfect", "brilliant", "outstanding", "incredible"}
	negativeWords := []string{"bad", "terrible", "awful", "hate", "worst", "horrible", "sad", "angry", "disgusting", "broken", "useless", "boring", "rude", "frustrated"}

	positiveScore := 0
	negativeScore := 0

	// Check for positive words
	for _, word := range positiveWords {
		if strings.Contains(textLower, word) {
			positiveScore++
		}
	}

	// Check for negative words
	for _, word := range negativeWords {
		if strings.Contains(textLower, word) {
			negativeScore++
		}
	}

	var sentimentType string
	var score float64
	confidence := 0.8

	if positiveScore > negativeScore {
		sentimentType = "positive"
		score = 0.5 + float64(positiveScore)*0.2
		if score > 1.0 {
			score = 1.0
		}
	} else if negativeScore > positiveScore {
		sentimentType = "negative"
		score = -0.5 - float64(negativeScore)*0.2
		if score < -1.0 {
			score = -1.0
		}
	} else {
		sentimentType = "neutral"
		score = 0.0
		confidence = 0.5
	}

	fmt.Printf("Text: %s\nPositive words found: %d, Negative words found: %d\nSentiment: %s, Score: %.2f\n",
		text, positiveScore, negativeScore, sentimentType, score)

	return SentimentResponse{
		SentimentType: sentimentType,
		Score:         score,
		Confidence:    confidence,
	}
}

// Remove the old contains function - we're using strings.Contains now

func callGroq(text string) (SentimentResponse, error) {
	// Set your Groq API key here or use environment variable
	apiKey := os.Getenv("GROQ_API_KEY")

	url := "https://api.groq.com/openai/v1/chat/completions"

	prompt := fmt.Sprintf(`Analyze the sentiment of this text and respond with ONLY a JSON object in this exact format:
{"sentiment_type": "positive", "score": 0.8, "confidence": 0.9}

Where:
- sentiment_type: must be exactly "positive", "negative", or "neutral"
- score: float between -1.0 (most negative) and 1.0 (most positive)
- confidence: float between 0.0 and 1.0

Text to analyze: "%s"`, text)

	reqBody := GroqRequest{
		Model: "llama-3.1-8b-instant", // Fast Groq model
		Messages: []struct {
			Role    string `json:"role"`
			Content string `json:"content"`
		}{
			{Role: "user", Content: prompt},
		},
		MaxTokens:   100,
		Temperature: 0.1,
	}

	jsonBody, err := json.Marshal(reqBody)
	if err != nil {
		return SentimentResponse{}, fmt.Errorf("failed to marshal request: %v", err)
	}

	fmt.Printf("Groq API Request: %s\n", string(jsonBody))

	req, err := http.NewRequest("POST", url, bytes.NewBuffer(jsonBody))
	if err != nil {
		return SentimentResponse{}, fmt.Errorf("failed to create request: %v", err)
	}

	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer "+apiKey)

	client := &http.Client{Timeout: 30 * time.Second}
	resp, err := client.Do(req)
	if err != nil {
		return SentimentResponse{}, fmt.Errorf("HTTP request failed: %v", err)
	}
	defer resp.Body.Close()

	// Read response body
	bodyBytes, err := io.ReadAll(resp.Body)
	if err != nil {
		return SentimentResponse{}, fmt.Errorf("failed to read response: %v", err)
	}

	fmt.Printf("Groq API Status: %d\n", resp.StatusCode)
	fmt.Printf("Groq API Response: %s\n", string(bodyBytes))

	if resp.StatusCode != 200 {
		return SentimentResponse{}, fmt.Errorf("API returned status %d: %s", resp.StatusCode, string(bodyBytes))
	}

	var groqResp GroqResponse
	if err := json.Unmarshal(bodyBytes, &groqResp); err != nil {
		return SentimentResponse{}, fmt.Errorf("failed to unmarshal response: %v", err)
	}

	if len(groqResp.Choices) == 0 {
		return SentimentResponse{}, fmt.Errorf("no choices in API response")
	}

	// Parse the JSON response from Groq
	var sentiment SentimentResponse
	content := strings.TrimSpace(groqResp.Choices[0].Message.Content)

	// Remove any markdown code blocks if present
	content = strings.TrimPrefix(content, "```json")
	content = strings.TrimSuffix(content, "```")
	content = strings.TrimSpace(content)

	fmt.Printf("Parsing content: %s\n", content)

	err = json.Unmarshal([]byte(content), &sentiment)
	if err != nil {
		return SentimentResponse{}, fmt.Errorf("failed to parse sentiment JSON: %v, content: %s", err, content)
	}

	fmt.Printf("Groq Analysis - Text: %s\nResult: %+v\n", text, sentiment)
	return sentiment, nil
}
