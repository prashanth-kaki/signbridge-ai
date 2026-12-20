import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import './styles.css';

function App() {
  return (
    <main>
      <h1>SignBridge AI</h1>
      <p>
        Project scaffold — sign communication features are coming in later
        phases.
      </p>
    </main>
  );
}

const root = document.getElementById('root');

if (root === null) {
  throw new Error('Root element is missing');
}

createRoot(root).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
