import { BrowserRouter, Route, Routes } from "react-router-dom";
import Navbar from "./components/Navbar";
import AccountDetail from "./pages/AccountDetail";
import Alerts from "./pages/Alerts";
import Dashboard from "./pages/Dashboard";
import Model from "./pages/Model";
import Transactions from "./pages/Transactions";

export default function App() {
  return (
    <BrowserRouter>
      <div className="app-shell">
        <Navbar />
        <main className="main-content">
          <Routes>
            <Route path="/" element={<Dashboard />} />
            <Route path="/transactions" element={<Transactions />} />
            <Route path="/alerts" element={<Alerts />} />
            <Route path="/model" element={<Model />} />
            <Route path="/accounts/:id" element={<AccountDetail />} />
          </Routes>
        </main>
      </div>
    </BrowserRouter>
  );
}
