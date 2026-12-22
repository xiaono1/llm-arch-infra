import { Navbar } from './components/Navbar';
import { Hero } from './components/Hero';
import { ChapterAttention } from './components/ChapterAttention';
import { ChapterMoeEp } from './components/ChapterMoeEp';
import { ChapterCompute } from './components/ChapterCompute';
import { ChapterTimeline } from './components/ChapterTimeline';
import { Footer } from './components/Footer';

export function App() {
  return (
    <div className="min-h-screen bg-[#08090A] text-[#F4F1EA] selection:bg-[#D97757]/30">
      <Navbar />
      <main>
        <Hero />
        <ChapterAttention />
        <ChapterMoeEp />
        <ChapterCompute />
        <ChapterTimeline />
      </main>
      <Footer />
    </div>
  );
}

export default App;
