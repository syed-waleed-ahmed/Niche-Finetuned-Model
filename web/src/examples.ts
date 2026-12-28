/**
 * The questions offered in an empty chat, each with the title of the FastAPI
 * documentation page that covers it. Plain data, so scripts can import it too.
 */
export interface Example {
  question: string;
  topic: string;
}

export const EXAMPLES: readonly Example[] = [
  { question: "How do I return a 201 status code from a POST endpoint?", topic: "Response Status Code" },
  { question: "What does Depends do and when should I use it?", topic: "Dependencies" },
  { question: "How do I validate a request body with a Pydantic model?", topic: "Request Body" },
  { question: "How do I add a background task to a route?", topic: "Background Tasks" },
  { question: "How do I serve static files?", topic: "Static Files" },
  { question: "How do I write a test for an async endpoint with TestClient?", topic: "Async Tests" },
];
