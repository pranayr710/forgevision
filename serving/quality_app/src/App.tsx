/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import { BrowserRouter, Routes, Route } from "react-router-dom";
import Layout from "./components/Layout";
import Inspection from "./pages/Inspection";
import Dashboard from "./pages/Dashboard";
import Dataset from "./pages/Dataset";
import Defects from "./pages/Defects";

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route path="/" element={<Layout />}>
          <Route index element={<Inspection />} />
          <Route path="dashboard" element={<Dashboard />} />
          <Route path="dataset" element={<Dataset />} />
          <Route path="defects" element={<Defects />} />
        </Route>
      </Routes>
    </BrowserRouter>
  );
}
