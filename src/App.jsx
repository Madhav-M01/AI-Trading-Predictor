import { useState } from 'react'
// import './App.css'
import Home from './home.jsx'  // ← Capital 'H' (components must start with capital letter)

function App() {
  const [count, setCount] = useState(0)

  return (
    <>
      <Home />  {/* ← Capital 'H' and remove space */}
    </>
  )
}

export default App;